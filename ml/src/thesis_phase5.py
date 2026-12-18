"""Internal paired UCI experiment. Only the 27-input pipeline can be fitted here."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn import metrics

import thesis_phase3 as old
from thesis_phase3 import um, prep, raw, require

OUT = old.ROOT / 'ml/results/thesis_phase5'
MODEL = old.ROOT / 'ml/experiments/phase5/disposition27.joblib'
FIELD = 'discharge_disposition'
METRICS = ('roc_auc', 'average_precision', 'accuracy', 'precision', 'recall', 'f1', 'brier')
NAMES = ('26', '27', '30', '30-26', '27-26')
REPS = 5000
SEED = 42


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def columns():
    num, cat = um.feature_columns(True)
    expanded = [c for c in um.CATEGORICAL if c in cat or c == FIELD]
    require([c for c in expanded if c != FIELD] == cat and len(num + expanded) == 27, 'Feature set')
    return num, expanded


def experimental(dev, meta, fit):
    num, cat = columns()
    pipe = um.build_pipeline('xgboost', meta['hyperparameters'], num, cat, um.positive_weight(dev[um.TARGET]))
    frozen = joblib.load(um.MODEL_DIR / 'platform.joblib')
    expected = frozen.named_steps['model'].get_params()
    # XGBoost uses NaN as the missing sentinel, so ordinary dict equality is inappropriate.
    np.testing.assert_equal(pipe.named_steps['model'].get_params(), expected)
    if fit:
        require(not MODEL.exists(), 'Experimental artifact exists. Use replay or a fresh extraction.')
        pipe.fit(dev[num + cat], dev[um.TARGET])
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        with MODEL.open('xb') as f:
            joblib.dump(pipe, f, compress=3)
    else:
        reference = json.loads((OUT / 'uci.json').read_bytes())
        require(sha(MODEL) == reference['experimental_sha256'], 'Experimental artifact changed')
        pipe = joblib.load(MODEL)
    require(list(pipe.feature_names_in_) == num + cat and list(pipe.classes_) == [0, 1], 'Unexpected schema')
    return pipe


def summarize(y, score):
    pred = score >= .5
    result = [metrics.roc_auc_score(y, score), metrics.average_precision_score(y, score),
              metrics.accuracy_score(y, pred), metrics.precision_score(y, pred), metrics.recall_score(y, pred),
              metrics.f1_score(y, pred), metrics.brier_score_loss(y, score)]
    return result, metrics.confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()


class Ranked:
    """Sort once. Sum bootstrap weights by tied score (descending), preserving half credit for AUC ties."""
    def __init__(self, y, score):
        levels, bins = np.unique(-score, return_inverse=True)
        self.bins = bins
        self.size = len(levels)
        self.cut = int(np.sum(levels <= -.5))
        self.error = (score - y)**2

    def compute(self, weights, positive):
        counts = np.bincount(self.bins, weights, minlength=self.size)
        cases = np.bincount(self.bins, positive, minlength=self.size)
        cum, hits = counts.cumsum(), cases.cumsum()
        n, p = cum[-1], hits[-1]
        if p == 0 or p == n:
            raise ValueError('Single-class sample, no silent redrawing')
        # Each negative contributes all higher ranked positives plus half the tied positives.
        auc = ((counts-cases)*(hits-.5*cases)).sum() / (p*(n-p))
        ap = (cases*hits/np.maximum(cum, 1)).sum()/p
        k, tp = (cum[self.cut-1], hits[self.cut-1]) if self.cut else (0, 0)
        return [auc, ap, (n-k-p+2*tp)/n, tp/max(k, 1), tp/p, 2*tp/(p+k), (self.error*weights).sum()/n]


def paired(y, scores, patients, reps=REPS, seed=SEED):
    groups, index = np.unique(patients, return_inverse=True)
    n = len(groups)
    ranks = [Ranked(y, score) for score in scores]
    rng = np.random.default_rng(seed)
    samples = np.empty((reps, len(NAMES), len(METRICS)))
    for i in range(reps):
        multiplicity = np.bincount(rng.integers(0, n, size=n), minlength=n)
        weights = multiplicity[index]
        pos = weights*y
        row = samples[i]
        row[:3] = [rank.compute(weights, pos) for rank in ranks]
        row[3:] = row[[2, 1]] - row[0]
    require(np.isfinite(samples).all(), 'Undefined metrics')
    return samples


def disposition_table(dev, test):
    require(sha(raw.MAPPING_FILE) == 'f1bb82b471cb34649352597572c9b1fb00bd27f77b9f5a22a03dc3eb1039749e',
            'Unexpected UCI dictionary')
    mappings = raw.load_id_mappings()
    empty = raw.no_information_codes(mappings)
    field = FIELD + '_id'
    with raw.DATA_FILE.open(newline='', encoding='utf-8') as f:
        source = {r['encounter_id']: r[field] for r in csv.DictReader(f)}
    raw_counts = Counter(source.values())
    require(set(raw_counts) <= mappings[field].keys(), 'Unmapped raw ID')
    partitions = []
    for data in (dev, test):
        ids = data['encounter_id'].map(source)
        require(ids.map(lambda c: prep._id_category(field, c, mappings, empty)).equals(data[FIELD]),
                'Disposition coding mismatch')
        partitions.append(Counter(ids))
    return [dict(id=c, description=mappings[field][c], level=prep._id_category(field, c, mappings, empty),
                 raw=raw_counts[c], development=partitions[0][c], holdout=partitions[1][c])
            for c in sorted(mappings[field], key=int)]


def run(fit):
    before = old.fingerprint()
    meta, contract = [json.loads(p.read_bytes()) for p in (old.META, old.CONTRACT)]
    require(um.versions() == meta['versions'], 'Frozen environment mismatch')
    dev, test = um.split(um.load_dataset())
    for data, target in [(dev, (79471, 55981, 9005)), (test, (19845, 13996, 2298))]:
        require((len(data), data[um.GROUP].nunique(), data[um.TARGET].sum()) == target, 'Cohort mismatch')
    categories = disposition_table(dev, test)
    y = test[um.TARGET].to_numpy()
    baseline, full = [old.predict(name, test, meta, contract) for name in ('platform', 'full')]
    for s, expected in [(baseline, .647376), (full, .679424)]:
        require(round(float(metrics.roc_auc_score(y, s)), 6) == expected, 'Historical AUC mismatch')
    pipe = experimental(dev, meta, fit)
    extra = um.predict_positive(pipe, test).astype(float)
    scores = [baseline, extra, full]
    rows, matrices = zip(*(summarize(y, s) for s in scores))
    estimates = np.array([*rows, np.subtract(rows[2], rows[0]), np.subtract(rows[1], rows[0])])
    boot = paired(y, scores, test[um.GROUP].to_numpy(dtype=str))
    low, high = np.percentile(boot, [2.5, 97.5], axis=0, method='linear')
    table = [dict(model=name, metric=m, estimate=estimates[i,j], lower=low[i,j], upper=high[i,j])
             for i, name in enumerate(NAMES) for j, m in enumerate(METRICS)]
    cm = [dict(model=k, threshold=.5, tn=a, fp=b, fn=c, tp=d)
          for k, (a,b,c,d) in zip(NAMES[:3], matrices)]
    require(before == old.fingerprint(), 'Historical artifact changed')
    return dict(environment=um.versions(), development=old.counts(dev), holdout=old.counts(test),
                shared_patients=0, experimental_sha256=sha(MODEL), predictors=list(pipe.feature_names_in_),
                parameters=pipe.named_steps['model'].get_params() | {'missing': 'NaN'},
                inputs={p.relative_to(old.ROOT).as_posix(): h for p,h in old.FILES.items()},
                bootstrap=dict(repetitions=REPS, seed=SEED, valid=len(boot), patient_order='lexicographic',
                               generator='PCG64', percentile=[2.5, 97.5], method='linear'),
                intervals=table, confusion=cm, uci_disposition=categories)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fit27', action='store_true')
    parser.add_argument('--verify', action='store_true', help='Compare to reference aggregates without writing')
    args = parser.parse_args()
    results = run(args.fit27)
    file = OUT / 'uci.json'
    report = json.dumps(results, indent=2, allow_nan=False)
    if args.verify:
        saved = json.loads(file.read_bytes())
        for key in ('intervals', 'confusion', 'uci_disposition', 'bootstrap', 'predictors', 'development', 'holdout'):
            require(saved[key] == results[key], 'Replay mismatch: ' + key)
        print('All UCI estimates, intervals and counts match.')
        return
    OUT.mkdir(parents=True, exist_ok=True)
    file.write_text(report, encoding='utf-8')
    for key in ('intervals', 'confusion', 'uci_disposition'):
        with (OUT / (key + '.csv')).open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=results[key][0])
            w.writeheader()
            w.writerows(results[key])
    print(*[r for r in results['intervals'] if r['metric'] == 'roc_auc'], sep='\n')


if __name__ == '__main__':
    main()
