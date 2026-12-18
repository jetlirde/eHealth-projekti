"""Train and compare Logistic Regression, Random Forest and XGBoost for 30-day readmission (UCI cohort).

Runs in the separate ML environment (.venv-ml, versions in requirements-ml.lock.txt). Input: the ML-ready
primary cohort of uci_preprocessing.py with its fixed patient-grouped hold-out and 5 CV folds.

Protocol (docs/ml_model_comparison.md), fixed before any result was seen:
1. Development set = the 80% "train" patients, test set = the 20% "test" patients. They never mix.
2. Each algorithm gets a small grid. Every configuration is evaluated on the 5 predefined
   patient-grouped folds, and the one with the highest mean ROC-AUC is kept.
3. The three algorithms are compared on their CV results and select_model() picks one.
4. A platform-compatible variant (without the 4 predictors that Odoo cannot provide) of the selected
   configuration is compared with the full one on the same folds.
5. Both are then frozen, refit on the whole development set, and scored once on the test set.
All learned preprocessing (median imputation, log/scaling, one-hot vocabulary with rare-level grouping,
class weights) is fitted on the training part of each split only.

Usage (from the repository root):
    .venv-ml\\Scripts\\python.exe ml\\src\\uci_models.py run
"""
import argparse
import hashlib
import io
import json
import platform
import sys
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

import uci_preprocessing as prep

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / 'data' / 'processed' / 'ml' / 'uci_diabetes' / 'primary_all_encounters' / 'uci_readmission.csv'
RESULTS_DIR = PROJECT_ROOT / 'ml' / 'results' / 'uci_model_comparison'
MODEL_DIR = PROJECT_ROOT / 'ml' / 'models' / 'uci_readmission_v1'

SEED = 42
THRESHOLD = 0.5            # with class-balanced training, 0.5 is the balanced operating point
N_JOBS = 4
TARGET = prep.TARGET
GROUP = 'patient_nbr'
NOT_PREDICTORS = (*prep.METADATA, TARGET, *prep.AUDIT)
NUMERIC = (*prep.NUMERIC, *prep.ORDINAL, *prep.BINARY)
CATEGORICAL = (*prep.CATEGORICAL, *prep.HIGH_CARDINALITY)
LOG_COUNTS = ('number_outpatient', 'number_emergency', 'number_inpatient')   # heavy-tailed: log1p for LR
RARE_LEVEL_MIN_COUNT = 50        # category levels rarer than this in the training data -> "infrequent"
PLATFORM_UNAVAILABLE = tuple(k for k, (status, _) in prep.FEATURE_CONTRACT.items() if status == 'unavailable')

ALGORITHMS = ('logistic_regression', 'random_forest', 'xgboost')
GRIDS = {
    'logistic_regression': {'C': [0.01, 0.1, 1.0]},
    'random_forest': {'n_estimators': [300], 'max_depth': [10, 20], 'min_samples_leaf': [5, 20]},
    'xgboost': {'n_estimators': [200, 400], 'max_depth': [3, 5], 'learning_rate': [0.05, 0.1]},
}
# Model selection (step 3): highest mean CV ROC-AUC. Logistic Regression (the simplest model and the
# easiest to integrate and explain) is preferred if its ROC-AUC is within AUC_TOLERANCE of the best and
# its F1 within F1_TOLERANCE.
AUC_TOLERANCE = 0.005
F1_TOLERANCE = 0.01
# Platform-compatible check (step 4): loss in mean CV ROC-AUC
LOSS_SMALL, LOSS_LARGE = 0.01, 0.03
METRICS = ('accuracy', 'precision', 'recall', 'f1', 'roc_auc')


# --------------------------------------------------------------------------- data

def load_dataset(path=DATA_FILE):
    """The ML-ready cohort. Only empty cells are missing values (the categories 'none'/'missing' are data)."""
    return pd.read_csv(path, keep_default_na=False, na_values=[''],
                       dtype={'encounter_id': str, 'patient_nbr': str, 'holdout': str})


def feature_columns(platform_compatible=False):
    """(numeric, categorical) predictor columns; identifiers, target and audit columns are never included."""
    drop = set(PLATFORM_UNAVAILABLE) if platform_compatible else set()
    return ([c for c in NUMERIC if c not in drop], [c for c in CATEGORICAL if c not in drop])


def split(df):
    """(development, test) by the fixed patient-grouped hold-out; checks that no patient is in both."""
    dev, test = df[df['holdout'] == 'train'].reset_index(drop=True), df[df['holdout'] == 'test'].reset_index(drop=True)
    prep.assert_no_patient_overlap(set(dev[GROUP]), set(test[GROUP]))
    return dev, test


def cv_splits(dev):
    """The 5 predefined patient-grouped folds of the development set as (train_mask, validation_mask)."""
    for fold in sorted(dev['cv_fold'].dropna().unique()):
        validation = (dev['cv_fold'] == fold).to_numpy()
        prep.assert_no_patient_overlap(set(dev.loc[~validation, GROUP]), set(dev.loc[validation, GROUP]))
        yield int(fold), ~validation, validation


def positive_weight(y):
    """XGBoost scale_pos_weight from training labels: negatives / positives."""
    y = np.asarray(y)
    return float((y == 0).sum() / (y == 1).sum())


# --------------------------------------------------------------------------- pipelines

def build_pipeline(algorithm, params, numeric, categorical, scale_pos_weight=None):
    """Preprocessing + model in one sklearn Pipeline (the saved artifact). Everything learned is fitted in fit()."""
    one_hot = OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=RARE_LEVEL_MIN_COUNT, sparse_output=False)
    if algorithm == 'logistic_regression':
        counts = [c for c in numeric if c in LOG_COUNTS]
        others = [c for c in numeric if c not in LOG_COUNTS]
        transformers = [
            ('counts', Pipeline([('impute', SimpleImputer(strategy='median')),
                                 ('log1p', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
                                 ('scale', StandardScaler())]), counts),
            ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), others),
        ]
        model = LogisticRegression(C=params['C'], class_weight='balanced', max_iter=3000)
    else:
        transformers = [('numeric', SimpleImputer(strategy='median'), list(numeric))]
        if algorithm == 'random_forest':
            model = RandomForestClassifier(**params, max_features='sqrt', class_weight='balanced',
                                           n_jobs=N_JOBS, random_state=SEED)
        elif algorithm == 'xgboost':
            model = XGBClassifier(**params, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos_weight,
                                  tree_method='hist', eval_metric='logloss', n_jobs=N_JOBS, random_state=SEED)
        elif algorithm == 'majority':
            model = DummyClassifier(strategy='most_frequent')
        else:
            raise ValueError(algorithm)
    transformers.append(('categorical', one_hot, list(categorical)))
    return Pipeline([('preprocess', ColumnTransformer(transformers, verbose_feature_names_out=False)), ('model', model)])


def fit_pipeline(algorithm, params, data, platform_compatible=False):
    numeric, categorical = feature_columns(platform_compatible)
    pipeline = build_pipeline(algorithm, params, numeric, categorical, positive_weight(data[TARGET]))
    return pipeline.fit(data[numeric + categorical], data[TARGET])


def predict_positive(pipeline, data):
    return pipeline.predict_proba(data[list(pipeline.named_steps['preprocess'].feature_names_in_)])[:, 1]


# --------------------------------------------------------------------------- evaluation

def scores(y, probability, threshold=THRESHOLD):
    predicted = (probability >= threshold).astype(int)
    return {'accuracy': accuracy_score(y, predicted), 'precision': precision_score(y, predicted, zero_division=0),
            'recall': recall_score(y, predicted), 'f1': f1_score(y, predicted, zero_division=0),
            'roc_auc': roc_auc_score(y, probability)}


def summarise(per_fold):
    return {m: {'mean': float(np.mean([f[m] for f in per_fold])), 'std': float(np.std([f[m] for f in per_fold]))}
            for m in METRICS}


def cross_validate(algorithm, params, dev, platform_compatible=False):
    """Per-fold scores and out-of-fold probabilities on the 5 patient-grouped folds."""
    out_of_fold = np.full(len(dev), np.nan)
    per_fold = []
    for fold, train, validation in cv_splits(dev):
        pipeline = fit_pipeline(algorithm, params, dev[train], platform_compatible)
        probability = predict_positive(pipeline, dev[validation])
        out_of_fold[validation] = probability
        per_fold.append({'fold': fold, **scores(dev.loc[validation, TARGET], probability)})
    return per_fold, out_of_fold


def select_model(cv_best):
    """The selection rule of the protocol, applied to {algorithm: summary} of each algorithm's best configuration."""
    best = max(cv_best, key=lambda a: cv_best[a]['roc_auc']['mean'])
    lr = cv_best.get('logistic_regression')
    if lr and best != 'logistic_regression' \
            and cv_best[best]['roc_auc']['mean'] - lr['roc_auc']['mean'] <= AUC_TOLERANCE \
            and cv_best[best]['f1']['mean'] - lr['f1']['mean'] <= F1_TOLERANCE:
        return 'logistic_regression', f'within {AUC_TOLERANCE} ROC-AUC and {F1_TOLERANCE} F1 of {best}: simpler model preferred'
    return best, 'highest mean CV ROC-AUC' + ('' if best == 'logistic_regression' else
                                               f', more than {AUC_TOLERANCE} ROC-AUC or {F1_TOLERANCE} F1 above Logistic Regression')


def loss_category(delta_auc):
    return 'small' if delta_auc < LOSS_SMALL else 'moderate' if delta_auc <= LOSS_LARGE else 'large'


def encoded_to_original(name, categorical):
    """The original predictor of an encoded column name ('medical_specialty_Cardiology' -> 'medical_specialty')."""
    matches = [c for c in categorical if name == c or name.startswith(c + '_')]
    return max(matches, key=len) if matches else name


def importances(pipeline, algorithm, data, top=12, min_support=0.01):
    """Most influential predictors of a fitted pipeline (development data only). Associations, not causes."""
    preprocess = pipeline.named_steps['preprocess']
    names = list(preprocess.get_feature_names_out())
    model = pipeline.named_steps['model']
    numeric, categorical = feature_columns()
    if algorithm == 'logistic_regression':
        values = model.coef_[0]
        # Share of development rows in each one-hot level: a large coefficient on a level that covers
        # 0.1% of encounters says little about the model as a whole, so such levels are listed apart.
        support = preprocess.transform(data[list(preprocess.feature_names_in_)]).mean(axis=0)
        numeric_terms = sorted(((n, v) for n, v in zip(names, values) if n in numeric), key=lambda t: -abs(t[1]))
        levels = sorted(((n, v, s) for n, v, s in zip(names, values, support) if n not in numeric), key=lambda t: -abs(t[1]))
        return {'kind': 'coefficient (log-odds): per standard deviation for numeric predictors (log1p first for visit '
                        'counts), per one-hot category level',
                'numeric_predictors': [{'feature': n, 'value': round(float(v), 4)} for n, v in numeric_terms],
                f'category_levels_with_support_ge_{min_support}': [
                    {'feature': n, 'value': round(float(v), 4), 'support': round(float(s), 4)}
                    for n, v, s in levels if s >= min_support][:top],
                'largest_category_levels_any_support': [
                    {'feature': n, 'value': round(float(v), 4), 'support': round(float(s), 4)} for n, v, s in levels[:5]]}
    values = model.feature_importances_
    by_original = {}
    for name, value in zip(names, values):
        original = encoded_to_original(name, categorical)
        by_original[original] = by_original.get(original, 0.0) + float(value)
    order = np.argsort(-values)[:top]
    return {'kind': 'impurity importance (RF) / gain-based importance (XGBoost), normalised to sum 1',
            'top_encoded': [{'feature': names[i], 'value': round(float(values[i]), 4)} for i in order],
            'by_original_predictor': [{'feature': k, 'value': round(v, 4)}
                                      for k, v in sorted(by_original.items(), key=lambda kv: -kv[1])[:top]]}


def serialised_size(pipeline):
    """Bytes of the joblib-serialised pipeline: what the platform would have to load."""
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    return buffer.tell()


def versions():
    return {'python': platform.python_version(), 'scikit-learn': sklearn.__version__, 'xgboost': xgboost.__version__,
            'numpy': np.__version__, 'pandas': pd.__version__, 'joblib': joblib.__version__}


# --------------------------------------------------------------------------- experiment

def run(results_dir=RESULTS_DIR, model_dir=MODEL_DIR):
    started = time.perf_counter()
    df = load_dataset()
    dev, test = split(df)
    log = {'dataset': {'file': str(DATA_FILE), 'sha256': hashlib.sha256(DATA_FILE.read_bytes()).hexdigest(),
                       'rows': len(df), 'development': {'rows': len(dev), 'patients': dev[GROUP].nunique(),
                                                         'positives': int(dev[TARGET].sum())},
                       'test': {'rows': len(test), 'patients': test[GROUP].nunique(), 'positives': int(test[TARGET].sum())}},
           'protocol': {'seed': SEED, 'threshold': THRESHOLD, 'grids': GRIDS, 'auc_tolerance': AUC_TOLERANCE,
                        'f1_tolerance': F1_TOLERANCE, 'platform_loss_thresholds': [LOSS_SMALL, LOSS_LARGE],
                        'rare_level_min_count': RARE_LEVEL_MIN_COUNT, 'platform_unavailable': PLATFORM_UNAVAILABLE},
           'versions': versions(), 'cv': {}}
    print(f'development {len(dev):,} rows / {dev[GROUP].nunique():,} patients, test {len(test):,} / {test[GROUP].nunique():,}')

    # Step 2: grids (+ majority baseline) on the 5 patient-grouped folds
    out_of_fold, best = {}, {}
    for algorithm in ('majority', *ALGORITHMS):
        grid = GRIDS.get(algorithm, {'': [None]})
        configs = [dict(zip(grid, values)) for values in product(*grid.values())] if algorithm != 'majority' else [{}]
        log['cv'][algorithm] = []
        for params in configs:
            t0 = time.perf_counter()
            per_fold, oof = cross_validate(algorithm, params, dev)
            entry = {'params': params, 'summary': summarise(per_fold), 'per_fold': per_fold,
                     'seconds': round(time.perf_counter() - t0, 1)}
            log['cv'][algorithm].append(entry)
            print(f'{algorithm:20} {json.dumps(params):70} AUC {entry["summary"]["roc_auc"]["mean"]:.4f} '
                  f'F1 {entry["summary"]["f1"]["mean"]:.4f} ({entry["seconds"]} s)', flush=True)
            if algorithm not in best or entry['summary']['roc_auc']['mean'] > best[algorithm]['summary']['roc_auc']['mean']:
                best[algorithm] = entry
                out_of_fold[algorithm] = oof

    # Step 3: selection on CV only
    selected, reason = select_model({a: best[a]['summary'] for a in ALGORITHMS})
    params = best[selected]['params']
    log['best'] = {a: {'params': best[a]['params'], 'summary': best[a]['summary']} for a in ('majority', *ALGORITHMS)}
    log['selection'] = {'algorithm': selected, 'params': params, 'reason': reason}
    print(f'selected: {selected} {params} ({reason})', flush=True)

    # Step 4: platform-compatible variant of the selected configuration, same folds
    platform_folds, platform_oof = cross_validate(selected, params, dev, platform_compatible=True)
    platform_summary = summarise(platform_folds)
    delta = best[selected]['summary']['roc_auc']['mean'] - platform_summary['roc_auc']['mean']
    log['platform_check'] = {'removed_predictors': PLATFORM_UNAVAILABLE, 'cv_summary': platform_summary,
                             'per_fold': platform_folds, 'delta_roc_auc': delta,
                             'delta_f1': best[selected]['summary']['f1']['mean'] - platform_summary['f1']['mean'],
                             'loss': loss_category(delta)}
    print(f'platform-compatible: AUC {platform_summary["roc_auc"]["mean"]:.4f} (delta {delta:+.4f}, {loss_category(delta)} loss)')

    # Step 5: freeze, refit on the development set, score once on the test set
    final = {'full': fit_pipeline(selected, params, dev), 'platform': fit_pipeline(selected, params, dev, True)}
    test_probability = {name: predict_positive(p, test) for name, p in final.items()}
    log['test'] = {}
    for name, probability in test_probability.items():
        predicted = (probability >= THRESHOLD).astype(int)
        tn, fp, fn, tp = confusion_matrix(test[TARGET], predicted).ravel()
        log['test'][name] = {**scores(test[TARGET], probability),
                             'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}}
    majority_test = scores(test[TARGET], np.zeros(len(test)))
    log['test']['majority_baseline'] = majority_test
    print('test:', json.dumps({k: {m: round(v, 4) for m, v in r.items() if m in METRICS} for k, r in log['test'].items()}))

    # Interpretation: each algorithm's best configuration fitted on the development set (no test data)
    fitted = {a: final['full'] if a == selected else fit_pipeline(a, best[a]['params'], dev) for a in ALGORITHMS}
    log['importance'] = {a: importances(p, a, dev) for a, p in fitted.items()}
    log['artifact_size_bytes'] = {a: serialised_size(p) for a, p in fitted.items()}

    save_artifacts(final, selected, params, log, test, test_probability, model_dir)
    plot_roc(dev, out_of_fold, test, test_probability['full'], selected, best, results_dir)
    log['seconds'] = round(time.perf_counter() - started, 1)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / 'results.json').write_text(json.dumps(log, indent=2, default=_json) + '\n', encoding='utf-8')
    (results_dir / 'summary.md').write_text(summary_markdown(log) + '\n', encoding='utf-8')
    print(f'done in {log["seconds"]} s -> {results_dir}')
    return log


def _json(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(type(value))


def save_artifacts(final, selected, params, log, test, test_probability, model_dir):
    """Save both frozen pipelines with their metadata, then check that reloading reproduces the predictions."""
    model_dir.mkdir(parents=True, exist_ok=True)
    reload_identical = {}
    for name, pipeline in final.items():
        path = model_dir / f'{name}.joblib'
        joblib.dump(pipeline, path)
        reloaded = joblib.load(path)
        reload_identical[name] = bool(np.array_equal(predict_positive(reloaded, test), test_probability[name]))
    numeric_full, categorical_full = feature_columns()
    numeric_platform, categorical_platform = feature_columns(True)
    metadata = {
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'task': '30-day readmission (readmitted_30d) after an inpatient encounter of a patient with diabetes',
        'training_data': {**log['dataset']['development'], 'source': log['dataset']['file'],
                          'source_sha256': log['dataset']['sha256'], 'holdout': 'train (80% of patients)'},
        'algorithm': selected, 'hyperparameters': params, 'threshold': THRESHOLD, 'seed': SEED,
        'class_imbalance': 'class_weight=balanced' if selected != 'xgboost' else 'scale_pos_weight = negatives/positives of the training data',
        'artifacts': {
            'full.joblib': {'input_features': numeric_full + categorical_full, 'numeric': numeric_full,
                            'categorical': categorical_full, 'cv': log['best'][selected]['summary'], 'test': log['test']['full']},
            'platform.joblib': {'input_features': numeric_platform + categorical_platform, 'numeric': numeric_platform,
                                'categorical': categorical_platform, 'removed': list(PLATFORM_UNAVAILABLE),
                                'cv': log['platform_check']['cv_summary'], 'test': log['test']['platform']},
        },
        'never_inputs': list(NOT_PREDICTORS),
        'versions': log['versions'],
        'reload_gives_identical_predictions': reload_identical,
        'usage': "joblib.load(path).predict_proba(frame[input_features])[:, 1] >= threshold",
    }
    (model_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2, default=_json) + '\n', encoding='utf-8')
    log['artifacts'] = {'directory': str(model_dir), 'reload_gives_identical_predictions': reload_identical}


def plot_roc(dev, out_of_fold, test, selected_test_probability, selected, best, results_dir):
    import matplotlib  # noqa: PLC0415
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt  # noqa: PLC0415

    labels = {'logistic_regression': 'Logistic Regression', 'random_forest': 'Random Forest', 'xgboost': 'XGBoost'}
    figure, axis = plt.subplots(figsize=(6, 6))
    for algorithm, style in zip(ALGORITHMS, ('-', '--', '-.')):
        fpr, tpr, _ = roc_curve(dev[TARGET], out_of_fold[algorithm])
        auc = best[algorithm]['summary']['roc_auc']['mean']
        axis.plot(fpr, tpr, style, linewidth=1.3, label=f'{labels[algorithm]}, 5-fold CV (mean AUC {auc:.3f})')
    fpr, tpr, _ = roc_curve(test[TARGET], selected_test_probability)
    axis.plot(fpr, tpr, color='black', linewidth=2.4,
              label=f'Selected: {labels[selected]}, hold-out test (AUC {roc_auc_score(test[TARGET], selected_test_probability):.3f})')
    axis.plot([0, 1], [0, 1], color='grey', linewidth=0.8, linestyle=':', label='Chance (AUC 0.500)')
    axis.set(xlabel='False positive rate (1 - specificity)', ylabel='True positive rate (sensitivity)',
             title='30-day readmission: ROC curves', xlim=(0, 1), ylim=(0, 1))
    axis.legend(loc='lower right', fontsize=8)
    axis.grid(alpha=0.3)
    figure.tight_layout()
    results_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf'):
        figure.savefig(results_dir / f'roc_curves.{suffix}', dpi=200)
    plt.close(figure)


def summary_markdown(log):
    names = {'majority': 'Majority baseline', 'logistic_regression': 'Logistic Regression',
             'random_forest': 'Random Forest', 'xgboost': 'XGBoost'}
    lines = ['| Model (5-fold patient-grouped CV, mean ± SD) | Accuracy | Precision | Recall | F1 | ROC-AUC |',
             '|---|---:|---:|---:|---:|---:|']
    for algorithm in ('majority', *ALGORITHMS):
        s = log['best'][algorithm]['summary']
        lines.append(f'| {names[algorithm]} | ' + ' | '.join(f'{s[m]["mean"]:.3f} ± {s[m]["std"]:.3f}' for m in METRICS) + ' |')
    lines += ['', f'Selected: {names[log["selection"]["algorithm"]]} {log["selection"]["params"]} ({log["selection"]["reason"]})',
              '', '| Hold-out test | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, result in log['test'].items():
        cm = result.get('confusion_matrix', {})
        lines.append(f'| {name} | ' + ' | '.join(f'{result[m]:.3f}' for m in METRICS) + ' | '
                     + ' | '.join(str(cm.get(k, '')) for k in ('tn', 'fp', 'fn', 'tp')) + ' |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('command', choices=['run'])
    parser.parse_args()
    run()
    return 0


if __name__ == '__main__':
    sys.exit(main())
