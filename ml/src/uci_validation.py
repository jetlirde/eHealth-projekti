"""Final validation of the selected readmission model: calibration, threshold, hold-out, subgroups, feature gap.

Runs in .venv-ml. Uses the frozen configuration of ml/models/uci_readmission_v1 (XGBoost 400 trees, depth
3, learning rate 0.05) and the fixed patient-grouped split of the dataset phase. Protocol
(docs/final_validation.md), fixed in the constants below before any result was seen:

* Every choice is made on the DEVELOPMENT set (80% of patients) from out-of-fold scores of the 5
  predefined patient-grouped folds: the calibration method (Platt/sigmoid or isotonic, cross-fitted so a
  fold is never calibrated with its own labels) and the decision threshold (highest mean CV F1 over a
  small range).
* The hold-out TEST set is scored once with the saved, frozen pipelines (full.joblib, platform.joblib).
  The calibrator applied to it is fitted on the development out-of-fold scores only.
* Ranking performance (ROC-AUC) and probability calibration (Brier score, calibration slope, ...) are
  reported separately.

Subcommands:
    model        calibration, threshold, hold-out, subgroups, feature-gap ablation, figures
    latency      response time of the running ML service (scripts/run_ml_service.ps1)
    integration  compares Odoo's stored scores (scripts/check_ml_integration.py) with direct inference
Usage: .venv-ml\\Scripts\\python.exe ml\\src\\uci_validation.py model
"""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score

import uci_models as um

RESULTS_DIR = um.PROJECT_ROOT / 'ml' / 'results' / 'final_validation'
MODEL_DIR = um.MODEL_DIR
THRESHOLDS = tuple(round(0.30 + 0.05 * i, 2) for i in range(9))          # 0.30 ... 0.70
CALIBRATION_METHODS = ('sigmoid', 'isotonic')
# A calibrated probability is considered reliable (on cross-fitted development scores) only if ALL hold:
RELIABILITY = {'brier_skill_score_min': 0.0, 'calibration_in_the_large_max': 0.01,
               'calibration_slope_range': (0.8, 1.2), 'ece_max': 0.02}
SUBGROUP_MIN_CLASS = 30         # ROC-AUC of a subgroup only with >= 30 positives and >= 30 negatives
AGE_GROUPS = (('<40', 0, 30), ('40-59', 40, 50), ('60-79', 60, 70), ('80+', 80, 90))   # by age_decade
RACE_ORDER = ('Caucasian', 'AfricanAmerican', 'Hispanic', 'Asian', 'Other', 'missing')


# --------------------------------------------------------------------------- calibration

def fit_calibrator(method, scores, y):
    """A monotone map from model scores to probabilities, fitted on (scores, y)."""
    scores = np.asarray(scores, dtype=float)
    if method == 'sigmoid':                                     # Platt scaling on the score
        model = LogisticRegression(C=1e6, max_iter=1000).fit(scores.reshape(-1, 1), y)
        return lambda s: model.predict_proba(np.asarray(s, dtype=float).reshape(-1, 1))[:, 1]
    if method == 'isotonic':
        model = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0).fit(scores, y)
        return lambda s: model.predict(np.asarray(s, dtype=float))
    raise ValueError(method)


def cross_fitted(method, scores, y, folds):
    """Calibrated out-of-fold scores: each fold is mapped by a calibrator fitted on the other folds only."""
    scores, y, folds = np.asarray(scores, dtype=float), np.asarray(y), np.asarray(folds)
    calibrated = np.empty_like(scores)
    for fold in np.unique(folds):
        held_out = folds == fold
        calibrated[held_out] = fit_calibrator(method, scores[~held_out], y[~held_out])(scores[held_out])
    return calibrated


def calibration_metrics(y, p, bins=10):
    """Brier score (and skill vs. predicting the prevalence), calibration-in-the-large, calibration
    slope/intercept (logistic recalibration on logit p), expected calibration error over quantile bins."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    brier = float(np.mean((p - y) ** 2))
    prevalence = float(y.mean())
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    recalibration = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    index = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, len(edges) - 2)
    curve = [{'mean_predicted': float(p[index == b].mean()), 'observed': float(y[index == b].mean()),
              'n': int((index == b).sum())} for b in range(len(edges) - 1) if (index == b).any()]
    ece = sum(c['n'] / len(y) * abs(c['mean_predicted'] - c['observed']) for c in curve)
    return {'brier': brier, 'brier_reference_prevalence': prevalence * (1 - prevalence),
            'brier_skill_score': 1 - brier / (prevalence * (1 - prevalence)),
            'mean_predicted': float(p.mean()), 'observed_rate': prevalence,
            'calibration_in_the_large': float(p.mean() - prevalence),
            'calibration_slope': float(recalibration.coef_[0][0]), 'calibration_intercept': float(recalibration.intercept_[0]),
            'ece': float(ece), 'curve': curve}


def is_reliable(metrics):
    low, high = RELIABILITY['calibration_slope_range']
    return (metrics['brier_skill_score'] > RELIABILITY['brier_skill_score_min']
            and abs(metrics['calibration_in_the_large']) <= RELIABILITY['calibration_in_the_large_max']
            and low <= metrics['calibration_slope'] <= high and metrics['ece'] <= RELIABILITY['ece_max'])


# --------------------------------------------------------------------------- threshold, subgroups

def threshold_table(y, scores, folds):
    """Mean over the CV folds of the threshold metrics, for each threshold in THRESHOLDS."""
    y, scores, folds = np.asarray(y), np.asarray(scores), np.asarray(folds)
    table = []
    for threshold in THRESHOLDS:
        per_fold = [um.scores(y[folds == f], scores[folds == f], threshold) for f in np.unique(folds)]
        flagged = [float(np.mean(scores[folds == f] >= threshold)) for f in np.unique(folds)]
        table.append({'threshold': threshold, **{m: float(np.mean([r[m] for r in per_fold])) for m in
                                                 ('accuracy', 'precision', 'recall', 'f1')},
                      'f1_sd': float(np.std([r['f1'] for r in per_fold])), 'flagged_share': float(np.mean(flagged))})
    return table


def choose_threshold(table):
    """Highest mean CV F1; a tie goes to the threshold closest to 0.5."""
    return max(table, key=lambda row: (round(row['f1'], 4), -abs(row['threshold'] - 0.5)))['threshold']


def hanley_mcneil_se(area, n_positive, n_negative):
    q1, q2 = area / (2 - area), 2 * area ** 2 / (1 + area)
    return math.sqrt((area * (1 - area) + (n_positive - 1) * (q1 - area ** 2)
                      + (n_negative - 1) * (q2 - area ** 2)) / (n_positive * n_negative))


def subgroup_row(name, y, scores, threshold):
    y, scores = np.asarray(y), np.asarray(scores)
    positives, negatives = int(y.sum()), int(len(y) - y.sum())
    row = {'subgroup': name, 'rows': int(len(y)), 'positives': positives, 'positive_rate': positives / len(y) if len(y) else None}
    metrics = um.scores(y, scores, threshold) if positives and negatives else {}
    row.update({m: metrics.get(m) for m in ('precision', 'recall', 'f1')})
    if positives >= SUBGROUP_MIN_CLASS and negatives >= SUBGROUP_MIN_CLASS:
        auc = metrics['roc_auc']
        se = hanley_mcneil_se(auc, positives, negatives)
        row.update(roc_auc=auc, roc_auc_ci95=(auc - 1.96 * se, auc + 1.96 * se))
    else:
        row.update(roc_auc=None, roc_auc_ci95=None, note=f'fewer than {SUBGROUP_MIN_CLASS} positives or negatives: AUC not reported')
    return row


def subgroups(test, scores, threshold):
    y = test[um.TARGET].to_numpy()
    rows = {'gender': [subgroup_row(label, y[mask], scores[mask], threshold) for label, mask in
                       (('female', (test['gender_female'] == 1).to_numpy()), ('male', (test['gender_female'] == 0).to_numpy()))],
            'age': [subgroup_row(label, y[mask], scores[mask], threshold) for label, low, high in AGE_GROUPS
                    for mask in [((test['age_decade'] >= low) & (test['age_decade'] <= high)).to_numpy()]],
            'race_descriptive': [subgroup_row(label, y[mask], scores[mask], threshold) for label in RACE_ORDER
                                 for mask in [(test['race'] == label).to_numpy()]]}
    return rows


# --------------------------------------------------------------------------- feature gap

def feature_sets():
    """Platform features, plus each unavailable predictor added back alone. Never identifiers."""
    numeric, categorical = um.feature_columns(platform_compatible=True)
    sets = {'platform (26)': (numeric, categorical)}
    for name in um.PLATFORM_UNAVAILABLE:
        if name in um.NUMERIC:
            sets[f'platform + {name}'] = ([c for c in um.NUMERIC if c in numeric or c == name], categorical)
        else:
            sets[f'platform + {name}'] = (numeric, [c for c in um.CATEGORICAL if c in categorical or c == name])
    sets['full (30)'] = um.feature_columns()
    return sets


def cross_validate_features(params, dev, numeric, categorical):
    per_fold = []
    for _, train, validation in um.cv_splits(dev):
        data = dev[train]
        pipeline = um.build_pipeline('xgboost', params, numeric, categorical, um.positive_weight(data[um.TARGET]))
        pipeline.fit(data[numeric + categorical], data[um.TARGET])
        per_fold.append(um.scores(dev.loc[validation, um.TARGET], um.predict_positive(pipeline, dev[validation])))
    return um.summarise(per_fold)


# --------------------------------------------------------------------------- model validation

def validate_model(results_dir=RESULTS_DIR):
    started = time.perf_counter()
    metadata = json.loads((MODEL_DIR / 'metadata.json').read_text(encoding='utf-8'))
    algorithm, params = metadata['algorithm'], metadata['hyperparameters']
    frozen = {name: joblib.load(MODEL_DIR / f'{name}.joblib') for name in ('full', 'platform')}
    df = um.load_dataset()
    dev, test = um.split(df)
    y_dev, y_test = dev[um.TARGET].to_numpy(), test[um.TARGET].to_numpy()
    folds = dev['cv_fold'].to_numpy()
    log = {'model': {'algorithm': algorithm, 'params': params, 'version': MODEL_DIR.name},
           'protocol': {'thresholds': THRESHOLDS, 'calibration_methods': CALIBRATION_METHODS, 'reliability': RELIABILITY,
                        'subgroup_min_class': SUBGROUP_MIN_CLASS, 'age_groups': AGE_GROUPS},
           'split': {'development': {'rows': len(dev), 'positives': int(y_dev.sum())},
                     'test': {'rows': len(test), 'positives': int(y_test.sum())}}}

    # Out-of-fold development scores of the frozen configuration (same folds as the model comparison)
    oof, cv = {}, {}
    for name, platform in (('full', False), ('platform', True)):
        per_fold, oof[name] = um.cross_validate(algorithm, params, dev, platform_compatible=platform)
        cv[name] = um.summarise(per_fold)
    test_scores = {name: um.predict_positive(pipeline, test) for name, pipeline in frozen.items()}
    log['cv_check'] = cv

    # 1. Calibration: choose on cross-fitted development scores, confirm once on the test set
    log['calibration'] = {}
    for name in ('full', 'platform'):
        development = {'uncalibrated': calibration_metrics(y_dev, oof[name])}
        for method in CALIBRATION_METHODS:
            calibrated = cross_fitted(method, oof[name], y_dev, folds)
            development[method] = {**calibration_metrics(y_dev, calibrated), 'roc_auc': float(roc_auc_score(y_dev, calibrated))}
        development['uncalibrated']['roc_auc'] = float(roc_auc_score(y_dev, oof[name]))
        chosen = min(CALIBRATION_METHODS, key=lambda m: development[m]['brier'])
        calibrator = fit_calibrator(chosen, oof[name], y_dev)                    # development data only
        test_result = {'uncalibrated': {**calibration_metrics(y_test, test_scores[name]),
                                        'roc_auc': float(roc_auc_score(y_test, test_scores[name]))},
                       chosen: {**calibration_metrics(y_test, calibrator(test_scores[name])),
                                'roc_auc': float(roc_auc_score(y_test, calibrator(test_scores[name])))}}
        log['calibration'][name] = {'development_cross_fitted': development, 'chosen_method': chosen,
                                    'reliable_on_development': is_reliable(development[chosen]),
                                    'test': test_result, 'reliable_on_test': is_reliable(test_result[chosen])}

    # 2. Threshold of the selected (full) model: development out-of-fold scores only
    table = threshold_table(y_dev, oof['full'], folds)
    threshold = choose_threshold(table)
    log['threshold'] = {'objective': 'highest mean 5-fold CV F1 on development data', 'table': table, 'chosen': threshold}

    # 3. Hold-out test, once, with the frozen full pipeline
    log['test'] = {}
    for label, t in (('threshold_0.5', 0.5), (f'threshold_{threshold}', threshold)):
        predicted = (test_scores['full'] >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
        log['test'][label] = {**um.scores(y_test, test_scores['full'], t), 'threshold': t,
                              'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}}
    log['test']['platform_threshold_0.5'] = um.scores(y_test, test_scores['platform'], 0.5)
    log['test']['majority_baseline'] = um.scores(y_test, np.zeros(len(y_test)))
    auc = log['test']['threshold_0.5']['roc_auc']
    se = hanley_mcneil_se(auc, int(y_test.sum()), int(len(y_test) - y_test.sum()))
    log['test']['roc_auc_ci95'] = (auc - 1.96 * se, auc + 1.96 * se)

    # 4. Subgroups on the test set (selected model, chosen threshold)
    log['subgroups'] = {'threshold': threshold, **subgroups(test, test_scores['full'], threshold)}

    # 5. Feature gap: add each unavailable predictor back to the platform set (development CV)
    log['feature_gap'] = {name: cross_validate_features(params, dev, numeric, categorical)
                          for name, (numeric, categorical) in feature_sets().items()}

    results_dir.mkdir(parents=True, exist_ok=True)
    figures(log, results_dir)
    log['seconds'] = round(time.perf_counter() - started, 1)
    (results_dir / 'model_validation.json').write_text(json.dumps(log, indent=2, default=_json) + '\n', encoding='utf-8')
    print(summary(log))
    return log


def _json(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(type(value))


def figures(log, results_dir):
    import matplotlib  # noqa: PLC0415
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt  # noqa: PLC0415

    # Calibration (reliability) curves: development cross-fitted, and the chosen method on the test set
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    titles = {'full': 'Selected model (30 predictors)', 'platform': 'Platform model (26 predictors)'}
    for axis, name in zip(axes, ('full', 'platform')):
        result = log['calibration'][name]
        for key, style in (('uncalibrated', 'o-'), ('sigmoid', 's-'), ('isotonic', '^-')):
            curve = result['development_cross_fitted'][key]['curve']
            label = {'uncalibrated': 'Uncalibrated score', 'sigmoid': 'Platt (sigmoid)', 'isotonic': 'Isotonic'}[key]
            axis.plot([c['mean_predicted'] for c in curve], [c['observed'] for c in curve], style, markersize=4,
                      linewidth=1.2, label=f'{label}, development (Brier {result["development_cross_fitted"][key]["brier"]:.4f})')
        chosen = result['chosen_method']
        curve = result['test'][chosen]['curve']
        axis.plot([c['mean_predicted'] for c in curve], [c['observed'] for c in curve], 'k--', linewidth=2,
                  label=f'{chosen.capitalize()}, hold-out test (Brier {result["test"][chosen]["brier"]:.4f})')
        axis.plot([0, 1], [0, 1], color='grey', linestyle=':', linewidth=0.8, label='Perfect calibration')
        axis.set(title=titles[name], xlabel='Mean predicted value (decile bin)', xlim=(0, 1), ylim=(0, 0.5))
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7, loc='upper left')
    axes[0].set_ylabel('Observed 30-day readmission rate')
    figure.tight_layout()
    for suffix in ('png', 'pdf'):
        figure.savefig(results_dir / f'calibration_curves.{suffix}', dpi=200)
    plt.close(figure)

    # Confusion matrices of the selected model on the hold-out test set
    keys = [k for k in log['test'] if k.startswith('threshold_')]
    figure, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4.4))
    for axis, key in zip(np.atleast_1d(axes), keys):
        cm = log['test'][key]['confusion_matrix']
        matrix = np.array([[cm['tn'], cm['fp']], [cm['fn'], cm['tp']]])
        axis.imshow(matrix, cmap='Blues')
        for (i, j), value in np.ndenumerate(matrix):
            axis.text(j, i, f'{value:,}', ha='center', va='center', fontsize=13,
                      color='white' if value > matrix.max() / 2 else 'black')
        axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['No readmission', 'Readmission'],
                 yticklabels=['No readmission', 'Readmitted <30 d'], xlabel='Predicted', ylabel='Actual',
                 title=f'Threshold {log["test"][key]["threshold"]} (F1 {log["test"][key]["f1"]:.3f})')
    figure.suptitle('Selected XGBoost model, hold-out test set (13,996 patients)', fontsize=11)
    figure.tight_layout()
    for suffix in ('png', 'pdf'):
        figure.savefig(results_dir / f'confusion_matrix.{suffix}', dpi=200)
    plt.close(figure)


def summary(log):
    lines = [f'cv check (full/platform AUC): {log["cv_check"]["full"]["roc_auc"]["mean"]:.4f} / '
             f'{log["cv_check"]["platform"]["roc_auc"]["mean"]:.4f}']
    for name, result in log['calibration'].items():
        dev, chosen = result['development_cross_fitted'], result['chosen_method']
        lines.append(f'calibration {name}: ' + '; '.join(
            f'{k} Brier {v["brier"]:.4f} BSS {v["brier_skill_score"]:+.4f} CITL {v["calibration_in_the_large"]:+.4f} '
            f'slope {v["calibration_slope"]:.2f} ECE {v["ece"]:.4f}' for k, v in dev.items())
            + f' -> chosen {chosen}, reliable dev {result["reliable_on_development"]}, test {result["reliable_on_test"]} '
              f'(test Brier {result["test"][chosen]["brier"]:.4f} vs uncalibrated {result["test"]["uncalibrated"]["brier"]:.4f})')
    lines.append('thresholds: ' + '; '.join(f'{r["threshold"]}: P {r["precision"]:.3f} R {r["recall"]:.3f} F1 {r["f1"]:.3f} '
                                            f'flag {r["flagged_share"]:.2f}' for r in log['threshold']['table']))
    lines.append(f'chosen threshold {log["threshold"]["chosen"]}')
    for key, value in log['test'].items():
        if isinstance(value, dict):
            lines.append(f'test {key}: ' + ', '.join(f'{m} {value[m]:.4f}' for m in um.METRICS))
    lines.append(f'test AUC 95% CI {log["test"]["roc_auc_ci95"]}')
    def number(value):
        return 'n/a' if value is None else f'{value:.3f}'
    for group in ('gender', 'age', 'race_descriptive'):
        lines.append(f'{group}: ' + '; '.join(
            f'{r["subgroup"]} n {r["rows"]} pos {number(r["positive_rate"])} AUC {number(r["roc_auc"])} '
            f'F1 {number(r["f1"])} R {number(r["recall"])} P {number(r["precision"])}' for r in log['subgroups'][group]))
    lines.append('feature gap: ' + '; '.join(f'{k} AUC {v["roc_auc"]["mean"]:.4f} F1 {v["f1"]["mean"]:.4f}'
                                             for k, v in log['feature_gap'].items()))
    return '\n'.join(lines)


# --------------------------------------------------------------------------- service latency, integration

def measure_latency(url='http://127.0.0.1:8091', requests_count=100, results_dir=RESULTS_DIR):
    """Round-trip time of POST /predict on the running local service (one warm-up request excluded)."""
    import httpx  # noqa: PLC0415
    contract = json.loads((um.PROJECT_ROOT / 'odoo' / 'custom_addons' / 'ehealth_core' / 'services' /
                           'readmission_model_contract.json').read_text(encoding='utf-8'))
    features = {f['name']: (2 if f['type'] == 'numeric' else f['categories'][0]) for f in contract['features']}
    with httpx.Client(base_url=url, timeout=10) as client:
        health = client.get('/health').json()
        first = time.perf_counter()
        client.post('/predict', json={'features': features}).raise_for_status()
        warm_up_ms = (time.perf_counter() - first) * 1000
        timings = []
        for _ in range(requests_count):
            start = time.perf_counter()
            client.post('/predict', json={'features': features}).raise_for_status()
            timings.append((time.perf_counter() - start) * 1000)
    timings.sort()
    result = {'url': url, 'model_version': health['model_version'], 'requests': requests_count, 'warm_up_ms': warm_up_ms,
              'mean_ms': statistics.fmean(timings), 'median_ms': statistics.median(timings), 'min_ms': timings[0],
              'p95_ms': timings[int(0.95 * len(timings)) - 1], 'max_ms': timings[-1]}
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / 'latency.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    return result


def check_integration(results_dir=RESULTS_DIR):
    """Odoo-stored scores (from scripts/check_ml_integration.py) vs. direct inference of platform.joblib."""
    e2e = json.loads((results_dir / 'e2e_odoo.json').read_text(encoding='utf-8'))
    pipeline = joblib.load(MODEL_DIR / 'platform.joblib')
    import pandas as pd  # noqa: PLC0415
    columns = list(pipeline.named_steps['preprocess'].feature_names_in_)
    differences = []
    for item in e2e['scored']:
        direct = float(pipeline.predict_proba(pd.DataFrame([item['features']], columns=columns))[0, 1])
        item['direct_score'] = direct
        differences.append(abs(round(direct, 4) - item['stored_score']))
    result = {'encounters_scored': len(e2e['scored']), 'max_abs_difference_4_decimals': max(differences, default=None),
              'all_feature_rows_have_26_inputs': all(len(i['features']) == 26 for i in e2e['scored']),
              'odoo': {k: v for k, v in e2e.items() if k != 'scored'}, 'scored': e2e['scored']}
    (results_dir / 'integration_check.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'scored'}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('command', choices=['model', 'latency', 'integration'])
    parser.add_argument('--url', default='http://127.0.0.1:8091')
    args = parser.parse_args()
    if args.command == 'model':
        validate_model()
    elif args.command == 'latency':
        measure_latency(args.url)
    else:
        check_integration()
    return 0


if __name__ == '__main__':
    sys.exit(main())
