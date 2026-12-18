"""Phase 3. Read-only replay of the two frozen UCI pipelines, no model fitting.

Run with .venv-ml/Scripts/python.exe -B ml/src/thesis_phase3.py from the project root.
Only aggregate results are published. Do not run the historical training/validation entry points.
"""
import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

import uci_models as um
import uci_preprocessing as prep
import uci_readmission_data as raw

ROOT = um.PROJECT_ROOT
OUT = ROOT / 'ml/results/thesis_phase3'
COMPARISON = um.RESULTS_DIR / 'results.json'
VALIDATION = ROOT / 'ml/results/final_validation/model_validation.json'
META = um.MODEL_DIR / 'metadata.json'
CONTRACT = ROOT / 'odoo/custom_addons/ehealth_core/services/readmission_model_contract.json'
FILES = {
    raw.DATA_FILE: '0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97',
    um.DATA_FILE: '391c9425c9028b94e1342ea47a4033e7566af9ebe099c0df39dff2b6effd447a',
    um.MODEL_DIR / 'full.joblib': '48ec49d4d34f5717ff4d8528e25f49054caef036169b2db04c44b71493f7797e',
    um.MODEL_DIR / 'platform.joblib': '936d5992cd97bfe9cd811ff82622eef6a6348d47adf6f6acd3a1030df9bd9419',
    META: '0d2438b2de774188c9c874eee74ecebf2211493778c7c20e6cc53b1efeb36aa1',
    CONTRACT: '8e4b9f72e40eca2522af09a2ef24b86c535a1286cfd2ab1411e594cd380edf72',
    COMPARISON: '9ea2e298b134ae2cc7c9a0f7dd7ec2fb7ab7743bf1583f55d9f50bb7ab69385e',
    VALIDATION: 'a8c7f821777adbbb2614e7f3aad5b63167b1e9b641f7e75a6e9de057670ebd47',
}
TOL = 1e-12
NAMES = ('logistic_regression', 'random_forest', 'xgboost')
FIXED = {'full': (0.50, 0.55), 'platform': (0.50,)}
DELTA = 'xgboost_minus_random_forest'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, label):
    require(abs(a - b) <= TOL, label)


def fingerprint():
    # Historical output directories are included even when a file is not used by this analysis.
    paths = set(FILES)
    for folder in (um.MODEL_DIR, COMPARISON.parent, VALIDATION.parent):
        paths.update(p for p in folder.rglob('*') if p.is_file())
    digest = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for path, expected in FILES.items():
        require(digest[path] == expected, f'Checksum failed for {path.name}')
    return digest


def counts(frame):
    return dict(rows=len(frame), patients=int(frame[um.GROUP].nunique()),
                positives=int(frame[um.TARGET].sum()), negatives=int(frame[um.TARGET].eq(0).sum()))


def medications(flags, expected):
    frequencies = flags.sum()
    selected = [key for key in flags if int(frequencies[key]) * 100 >= len(flags)]
    require(selected == list(expected), 'Medication set differs from historical list')
    return dict(rows=len(flags), selected=selected, counts={k: int(v) for k, v in frequencies.items()},
                percent={k: float(v * 100 / len(flags)) for k, v in frequencies.items()})


def cohort():
    keys = ['encounter_id', um.GROUP]
    drugs = list(raw.MEDICATION_COLUMNS)
    source = pd.read_csv(raw.DATA_FILE, usecols=keys + ['readmitted'] + drugs, dtype=str, keep_default_na=False)
    data = um.load_dataset()
    require(len(source) == 101766 and source[um.GROUP].nunique() == 71518, 'Unexpected raw population')
    require(source.encounter_id.is_unique and data.encounter_id.is_unique, 'Duplicate encounters')
    matched = source.set_index('encounter_id').loc[data.encounter_id].reset_index()
    require(matched[keys].equals(data[keys]), 'Encounter or patient mismatch')
    require(matched.readmitted.equals(data.readmitted_raw), 'Source label mismatch')
    y = matched.readmitted.map({'<30': 1, '>30': 0, 'NO': 0})
    require(y.notna().all() and y.equals(data[um.TARGET]), 'Incorrect target encoding')

    # Independently verify membership without replacing stored assignments.
    strata = source.readmitted.eq('<30').groupby(source[um.GROUP]).any()
    assignment = {}
    for positive in (True, False):
        members = sorted(strata.index[strata == positive],
                         key=lambda key: hashlib.sha256(f'42:{key}'.encode()).hexdigest())
        n = round(len(members) * 0.2)
        assignment.update({key: -1 if i < n else (i - n) % 5 for i, key in enumerate(members)})
    expected = data[um.GROUP].map(assignment)
    require((expected == data.cv_fold.fillna(-1)).all() and
            np.array_equal(data.holdout, np.where(expected == -1, 'test', 'train')) and
            data.cv_fold.isna().equals(data.holdout.eq('test')), 'Saved patient assignments differ')
    dev, test = um.split(data)
    partitions = dict(eligible=counts(data), development=counts(dev), holdout=counts(test))
    require([list(p.values()) for p in partitions.values()] ==
            [[99316, 69977, 11303, 88013], [79471, 55981, 9005, 70466], [19845, 13996, 2298, 17547]],
            'Unexpected cohort totals')
    require(not set(dev[um.GROUP]).intersection(test[um.GROUP]), 'Development/test patient overlap')
    require(test.encounter_id.equals(data.loc[data.holdout.eq('test'), 'encounter_id'].reset_index(drop=True)),
            'Test order changed')
    require(test[um.TARGET].equals(y[data.holdout.eq('test')].reset_index(drop=True)), 'Misaligned labels')

    require(source[drugs].isin(['No', 'Up', 'Down', 'Steady']).all().all(), 'Unknown drug value')
    original = source[drugs].ne('No')
    eligible = matched[drugs].ne('No')
    development = eligible[data.holdout.eq('train')].reset_index(drop=True)
    med = {name: medications(flags, prep.KEPT_MEDICATIONS) for name, flags in
           [('raw', original), ('eligible', eligible), ('development', development)]}
    folds = []
    for fold, train, valid in um.cv_splits(dev):
        require(not set(dev.loc[train, um.GROUP]).intersection(dev.loc[valid, um.GROUP]), 'Fold overlap')
        folds.append(dict(fold=fold, validation=counts(dev[valid]), patient_overlap=0))
        med[f'train_excluding_{fold}'] = medications(development[train], prep.KEPT_MEDICATIONS)
    require([r['fold'] for r in folds] == list(range(5)), 'Wrong fold indices')
    return test, partitions, folds, med


def saved_cv():
    # Subtract exact decimals serialized for each fold. Never derive a fold from a mean.
    history = json.loads(COMPARISON.read_bytes(), parse_float=Decimal)
    chosen = history['best']
    values = {}
    for name in NAMES:
        config, = (e for e in history['cv'][name] if e['params'] == chosen[name]['params'])
        require([f['fold'] for f in config['per_fold']] == list(range(5)), 'Incomplete fold series')
        values[name] = [f['roc_auc'] for f in config['per_fold']]
    values[DELTA] = [x - r for x, r in zip(values['xgboost'], values['random_forest'])]
    table = [{'statistic': f'fold_{i}', **{k: str(v[i]) for k, v in values.items()}} for i in range(5)]
    for label, fn in [('mean', lambda v: sum(v) / len(v)),
                      ('sd_ddof_0', lambda v: np.std(np.array(v, dtype=float), ddof=0)),
                      ('min', min), ('max', max)]:
        table.append({'statistic': label, **{k: str(fn(v)) for k, v in values.items()}})
    for name in NAMES:
        summary = chosen[name]['summary']['roc_auc']
        close(float(table[5][name]), float(summary['mean']), 'CV mean mismatch')
        close(float(table[6][name]), float(summary['std']), 'CV SD mismatch')
    require(history['selection']['algorithm'] == 'xgboost' and
            history['selection']['params'] == chosen['xgboost']['params'], 'Historical selection mismatch')
    return table


def predict(name, test, metadata, contract):
    file = um.MODEL_DIR / (name + '.joblib')
    pipeline = joblib.load(file)  # pinned SHA-256 verified before deserialization
    spec = metadata['artifacts'][file.name]
    columns = spec['input_features']
    number, category = um.feature_columns(name == 'platform')
    require(spec['numeric'] == number and spec['categorical'] == category and columns == number + category,
            'Unexpected schema')
    require(len(columns) == len(set(columns)) == (30 if name == 'full' else 26), 'Feature count')
    pre = pipeline.named_steps['preprocess']
    require(list(pre.feature_names_in_) == columns and not set(columns).intersection(um.NOT_PREDICTORS),
            'Feature order or forbidden input')
    model = pipeline.named_steps['model']
    require(isinstance(model, um.XGBClassifier) and
            all(model.get_params()[k] == v for k, v in metadata['hyperparameters'].items()), 'Wrong estimator')
    require(list(pipeline.classes_) == [0, 1], 'Positive class must be column 1')
    if name == 'platform':
        require(contract['artifact_sha256'] == FILES[file] and
                [f['name'] for f in contract['features']] == columns, 'Odoo contract mismatch')
        enc = pre.named_transformers_['categorical']
        levels = dict(zip(enc.feature_names_in_, enc.categories_))
        for field in contract['features']:
            key = field['name']
            require(field['type'] == ('numeric' if key in number else 'categorical'), 'Wrong input type')
            if key in category:
                require(list(levels[key]) == field['categories'], 'Category levels differ')
    frame = test.loc[:, columns]
    require(frame.index.equals(test[um.TARGET].index), 'Label alignment failed')
    proba = pipeline.predict_proba(frame)
    require(proba.shape == (len(test), 2) and np.isfinite(proba).all() and
            ((proba >= 0) & (proba <= 1)).all() and np.allclose(proba.sum(axis=1), 1, atol=1e-7, rtol=0),
            'Invalid score matrix')
    return proba[:, 1].astype(float)


def operating_point(name, cut, truth, scores, reference):
    selected = scores >= cut
    tn, fp, fn, tp = map(int, confusion_matrix(truth, selected, labels=[0, 1]).ravel())
    row = dict(model=name, threshold=f'{cut:.2f}', tn=tn, fp=fp, fn=fn, tp=tp,
               accuracy=accuracy_score(truth, selected), precision=precision_score(truth, selected),
               recall=recall_score(truth, selected), f1=f1_score(truth, selected), specificity=tn / (tn + fp))
    for key, value in reference['confusion_matrix'].items():
        require(row[key] == value, 'Historical confusion matrix mismatch')
    for key in ['accuracy', 'precision', 'recall', 'f1']:
        close(row[key], reference[key], 'Historical threshold metric mismatch')
    return row


def raw_metrics(truth, scores):
    # Reproduce the archived Brier and quantile-bin ECE without fitting the diagnostic slope.
    p = np.clip(scores, 1e-6, 1 - 1e-6)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
    bins = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, len(edges) - 2)
    ece = np.abs(np.bincount(bins, weights=p - truth)).sum() / len(p)
    return dict(roc_auc=float(roc_auc_score(truth, scores)), brier=float(np.mean((p - truth)**2)),
                ece=float(ece), mean_predicted=float(p.mean()))


def pr(truth, scores):
    precision, recall, thresholds = precision_recall_curve(truth, scores, pos_label=1, drop_intermediate=False)
    ap = float(average_precision_score(truth, scores, pos_label=1))
    require(len(precision) == len(recall) == len(thresholds) + 1 and
            np.all(np.diff(recall) <= 0) and np.all(np.diff(thresholds) > 0), 'Invalid PR coordinates')
    close(precision[0], truth.mean(), 'Prevalence mismatch')
    require(recall[0] == 1 and recall[-1] == 0 and precision[-1] == 1, 'Invalid PR endpoints')
    close(float(-np.dot(np.diff(recall), precision[:-1])), ap, 'AP step sum mismatch')
    return precision, recall, thresholds, ap


def evaluate():
    fingerprint()
    meta, contract, comparison, validation = (json.loads(p.read_bytes()) for p in
                                               (META, CONTRACT, COMPARISON, VALIDATION))
    require(meta['versions'] == comparison['versions'] == um.versions(), 'Version mismatch')
    require(meta['training_data']['source_sha256'] == comparison['dataset']['sha256'] == FILES[um.DATA_FILE],
            'Incorrect cohort provenance')
    require(um.MODEL_DIR.name == contract['model_version'] == validation['model']['version'] ==
            'uci_readmission_v1' and meta['algorithm'] == 'xgboost' and
            meta['hyperparameters'] == comparison['selection']['params'] == validation['model']['params'],
            'Model identity mismatch')
    test, population, folds, med = cohort()
    y = test[um.TARGET].to_numpy()
    summary = dict(version=um.MODEL_DIR.name, environment=um.versions(), absolute_tolerance=TOL,
                   sha256={p.relative_to(ROOT).as_posix(): h for p, h in FILES.items()},
                   population=population, patient_overlap=0, validation_folds=folds, medications_post_hoc=med,
                   selection_historical=comparison['selection'],
                   configurations={a: comparison['best'][a]['params'] for a in NAMES},
                   cv_roc_auc=saved_cv(), positive_class=1, score_column=1, baseline=float(y.mean()),
                   inference={}, calibration_historical={}, thresholds=[])
    curves = {}
    for name, cuts in FIXED.items():
        scores = predict(name, test, meta, contract)
        historical = validation['calibration'][name]
        raw_values = raw_metrics(y, scores)
        for k, v in raw_values.items():
            close(v, historical['test']['uncalibrated'][k], 'Raw metric mismatch: ' + k)
        close(raw_values['roc_auc'], comparison['test'][name]['roc_auc'], 'ROC-AUC mismatch')
        require(historical['chosen_method'] == 'sigmoid', 'Historical method changed')
        summary['calibration_historical'][name] = {
            'development_brier': {k: v['brier'] for k, v in historical['development_cross_fitted'].items()},
            'test_sigmoid': {k: v for k, v in historical['test']['sigmoid'].items() if k != 'curve'},
            'test_raw_slope': historical['test']['uncalibrated']['calibration_slope']}
        p, r, t, ap = pr(y, scores)
        for cut in cuts:
            ref = comparison['test'][name] if cut == 0.50 else validation['test']['threshold_0.55']
            row = operating_point(name, cut, y, scores, ref)
            index = np.searchsorted(t, cut)
            close(row['precision'], p[index], 'Precision marker mismatch')
            close(row['recall'], r[index], 'Recall marker mismatch')
            summary['thresholds'].append(row)
        summary['inference'][name] = dict(**raw_values, average_precision=ap, unique_thresholds=len(t),
                                          features=len(meta['artifacts'][name + '.joblib']['input_features']))
        curves[name] = (p, r)
    low, high = summary['thresholds'][:2]
    summary['full_change_055_minus_050'] = {k: high[k] - low[k] for k in list(low)[2:]}
    return summary, curves


def draw_chart(folder, summary, curves):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    def comma(x, places=4):
        return f'{x:.{places}f}'.replace('.', ',')

    blue, orange, grey = '#005B93', '#BD4C06', '#526473'
    with mpl.rc_context({'font.family': 'DejaVu Sans', 'font.size': 11, 'pdf.fonttype': 42,
                         'svg.fonttype': 'path', 'svg.hashsalt': 'uci-thesis-phase3',
                         'path.simplify': False, 'axes.labelcolor': '#152A38',
                         'text.color': '#152A38', 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, ax = plt.subplots(figsize=(8.2, 5.85), facecolor='white')
        fig.subplots_adjust(left=.116, right=.972, bottom=.145, top=.945)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_xlabel('Ndjeshmëria (Recall)', fontsize=13, labelpad=9)
        ax.set_ylabel('Precizioni (Precision)', fontsize=13, labelpad=9)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MultipleLocator(.2))
            axis.set_major_formatter(FuncFormatter(lambda x, _: comma(x, 1)))
        for spine in ax.spines.values():
            spine.set_color('#8396A0')
            spine.set_linewidth(.8)
        ax.tick_params(colors='#324A58', length=3.5, pad=6)
        ax.set_axisbelow(True)
        ax.grid(color='#E0E7EA', linewidth=.65)
        for name, label, color, style in [
                ('full', 'Modeli i plotë (30 tipare)', blue, '-'),
                ('platform', 'Modeli për Odoo (26 tipare)', orange, (0, (4, 2)))]:
            precision, recall = curves[name]
            ap = comma(summary['inference'][name]['average_precision'])
            ax.step(recall, precision, where='post', color=color, linewidth=1.6, linestyle=style,
                    label=f'{label}    AP = {ap}', zorder=4 if name == 'full' else 3)
        base = summary['baseline']
        ax.axhline(base, color=grey, linewidth=1.35, linestyle=(0, (1.1, 2)),
                   label=f'Prevalenca e klasës pozitive ({comma(100 * base, 2)}%)')
        legend = ax.legend(loc='upper right', bbox_to_anchor=(.99, .995), borderpad=1,
                           handlelength=3.1, labelspacing=.85, frameon=True, edgecolor='none',
                           facecolor='white', framealpha=1, title='Precizioni mesatar (AP)', alignment='left')
        legend.get_title().set_weight('bold')
        for row, marker, label_xy in zip(summary['thresholds'][:2], ['o', 'D'], [(.735, .335), (.435, .45)]):
            xy = (row['recall'], row['precision'])
            ax.plot(*xy, marker=marker, ms=8.3, color=blue, mec='white', mew=1.25, zorder=6)
            ax.annotate('Pragu ' + row['threshold'].replace('.', ','), xy, xytext=label_xy,
                        ha='center', va='bottom', color=blue, fontweight='bold',
                        arrowprops=dict(arrowstyle='-', color=blue, shrinkB=6, lw=1),
                        bbox=dict(fc='white', ec='none', pad=1.5), zorder=7)
        for suffix, metadata in [('png', {}), ('pdf', {'CreationDate': None}), ('svg', {'Date': None})]:
            fig.savefig(folder / ('precision_recall_curve.' + suffix), facecolor='white',
                        dpi=400, metadata=metadata)
        plt.close(fig)


def save_tables(folder, summary):
    for name, records in [('cross_validation_metrics', summary['cv_roc_auc']),
                          ('threshold_metrics', summary['thresholds'])]:
        with (folder / (name + '.csv')).open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    lines = ['# UCI Diabetes — development ROC-AUC by patient-grouped fold', '',
             '| Fold / statistic | Logistic regression | Random forest | XGBoost | XGBoost − RF |',
             '|---|---:|---:|---:|---:|']
    for record in summary['cv_roc_auc']:
        stat = record['statistic']
        label = 'SD (ddof = 0)' if stat == 'sd_ddof_0' else stat.replace('_', ' ').capitalize()
        scores = ' | '.join(f'{float(record[k]):.10f}' for k in NAMES)
        lines.append(f"| {label} | {scores} | {record[DELTA]} |")
    lines.extend(['', 'Each column is summarized across five equally weighted folds. '
                  'The difference column summarizes the paired fold differences.',
                  '', 'Logistic regression used C = 0.1. Random forest used 300 trees, depth 20 and a '
                  'minimum of 20 samples per leaf. XGBoost used 400 trees, depth 3 and a learning rate of 0.05.',
                  '', 'The highest mean met the historical selection rule. Fold variability alone does not '
                  'establish statistical superiority.', ''])
    (folder / 'cross_validation_metrics.md').write_text('\n'.join(lines), encoding='utf-8')
    (folder / 'evaluation_summary.json').write_text(
        json.dumps(summary, indent=2, allow_nan=False, ensure_ascii=False) + '\n', encoding='utf-8')


def main():
    before = fingerprint()
    summary, curves = evaluate()
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as temp:
        folder = Path(temp)
        save_tables(folder, summary)
        draw_chart(folder, summary, curves)
        require(before == fingerprint(), 'Historical evidence changed during evaluation')
        for path in folder.iterdir():
            path.replace(OUT / path.name)
    require(before == fingerprint(), 'Historical evidence changed during export')
    print('Verified frozen inputs, original splits, model schemas and raw metrics.')
    print(json.dumps(summary['inference'], indent=2))


if __name__ == '__main__':
    main()
