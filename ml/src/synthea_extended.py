"""Extended Synthea evaluation: can a larger Synthea population support 30-day readmission ML?

Runs in the ML environment (.venv-ml). Input: the per-batch outputs of scripts/run_synthea_batches.ps1, i.e. the
reference analysis CSV (scripts/analyze_synthea_fhir.py) and the leakage-safe feature CSV
(ml/src/readmission_features.py) of every independent 1,000-patient seed batch. Cohort, labels and the 54
features are the existing, validated definitions and are not changed here.

Protocol (docs/synthea_ml_extended_evaluation.md), fixed in the constants below before any new batch was analysed:
1. describe  per stage (5,000 = seeds 42-46, 10,000 = seeds 42-51): volume, labels, mechanisms, timing, seed
             replication, attribute dependence, feature availability, leakage audit (including a truncation test
             on the raw bundles), statistical suitability and the suitability criteria:
               tier A (statistical feasibility) and tier B (outcome reflects patient risk, not simulator structure).
2. models    only if tier A passes. Logistic Regression, Random Forest and XGBoost with pre-specified,
             untuned configurations, plus a prevalence and an index-admission lookup baseline, on 5 x 5
             repeated patient-grouped stratified folds. If tier B fails, this is a diagnostic experiment on
             what the models learn from the simulator, not a readmission risk model.
3. uci       recomputes the out-of-fold scores of the three selected UCI configurations (read-only) to add
             PR-AUC and calibration of all three on the same footing.
4. compare   Synthea vs UCI tables.
Outputs go to ml/results/synthea_extended/ only: never to ml/models/ or to the UCI result folders.

Usage (from the repository root):
    .venv-ml\\Scripts\\python.exe ml\\src\\synthea_extended.py protocol
    .venv-ml\\Scripts\\python.exe ml\\src\\synthea_extended.py settings-check <check run>\\fhir <pilot run>\\fhir
    .venv-ml\\Scripts\\python.exe ml\\src\\synthea_extended.py describe --stage stage1_5000 --raw-dir <raw>
    .venv-ml\\Scripts\\python.exe ml\\src\\synthea_extended.py models --stage stage2_10000
    .venv-ml\\Scripts\\python.exe ml\\src\\synthea_extended.py uci
    .venv-ml\\Scripts\\python.exe ml\\src\\synthea_extended.py compare --stage stage2_10000
"""
import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

import clinical_records
import readmission_features as features_pipeline
import uci_models as um
import uci_validation as uv

reference = features_pipeline.reference      # scripts/analyze_synthea_fhir.py
PROJECT_ROOT = um.PROJECT_ROOT
PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'
RESULTS_DIR = PROJECT_ROOT / 'ml' / 'results' / 'synthea_extended'
DEFAULT_RAW_DIR = Path(os.environ.get(reference.RAW_DIR_ENV) or reference.DEFAULT_RAW_DIR)

# ---- staged data: independent 1,000-living-patient batches, identical settings except the seed.
# Seed 42 is the existing pilot (docs/synthea_pilot_1000.md), reused unchanged.
RUN_NAME = 'synthea-4.0.0_p1000_seed{seed}_ref20261122_hist0_excl-Claim-ExplanationOfBenefit'
STAGES = {'stage1_5000': tuple(range(42, 47)), 'stage2_10000': tuple(range(42, 52))}

TARGET = features_pipeline.TARGET                       # readmitted_30d_unplanned (unchanged primary target)
ALL_CAUSE = 'readmitted_30d_all_cause'
FEATURES = features_pipeline.FEATURE_COLUMNS            # the 54 validated predictors
CATEGORICAL = features_pipeline.CATEGORICAL_FEATURES
GROUP = 'split_group'                                   # = patient

# ---- index groups of synthea_pilot_1000.md section 6, by the index admission's reason code (known at discharge)
INDEX_GROUPS = {
    '399261000': 'cabg_pathway',   # History of coronary artery bypass grafting: ICU transfer / ward after CABG
    '274531002': 'cabg_pathway',   # Abnormal findings diagnostic imaging heart: CABG work-up admission
    '88805009': 'chf',             # Chronic congestive heart failure
    '22298006': 'mi', '401303003': 'mi', '401314000': 'mi',   # myocardial infarction (any, STEMI, NSTEMI)
}
INDEX_GROUP_ORDER = ('cabg_pathway', 'chf', 'mi', 'other_unplanned', 'planned')

# ---- readmission mechanisms, identified by the readmission episode, classified from the module source
# (synthea-with-dependencies.jar, Synthea 4.0.0) BEFORE any new batch was analysed. "fixed" classes have an
# event probability that no patient attribute changes.
MECHANISMS = {
    'post_cabg_ward_readmission': {
        'class': 'fixed_probability', 'module': 'heart/cabg/postop.json',
        'rule': 'Post Discharge Outcomes: 10.6% -> Readmission to Ward after a uniform 1-30 day delay '
                '(0.65% death, 88.75% end); constant, no patient attribute involved'},
    'chf_flare': {
        'class': 'fixed_hazard_weak_state_dependence', 'module': 'congestive_heart_failure.json',
        'rule': 'after a CHF admission ending in 2005 or later, 70% (random) enter telemedicine; each day 1% '
                'Potential CHF Flare, of which 50% acute flare -> ED visit -> ICU if SBP < 90 / oxygen / shock, '
                'else 84% inpatient admission and 16% no admission'},
    'staged_cabg_workup': {
        'class': 'scheduled_pathway', 'module': 'heart (MI -> angiography -> CABG work-up)',
        'rule': 'admission for abnormal cardiac imaging that starts the CABG pathway; a planned procedure under '
                'the CMS planned-readmission logic, not recognised by the documented rules'},
}
FIXED_CLASSES = ('fixed_probability', 'scheduled_pathway')
MECHANISM_LABELS = {'post_cabg_ward_readmission': 'post-CABG ward readmission', 'chf_flare': 'CHF flare',
                    'staged_cabg_workup': 'staged CABG work-up', 'unclassified': 'unclassified'}
CABG_HISTORY = 'History of coronary artery bypass grafting (situation)'

# ---- suitability criteria (synthea_pilot_1000.md section 7, made operational)
CRITERIA = {
    # tier A: statistical feasibility of training and evaluating the three algorithms
    'A1_min_unplanned_events': 100,
    'A2_min_patients_with_event': 50,
    'A3_max_single_patient_event_share': 0.05,
    'A4_min_events_per_test_fold': 20,             # 5-fold patient-grouped stratified CV, every repeat seed
    'A5_riley_parameters': 10,                     # Riley et al. (2020) minimum sample size met for 10 parameters
    # tier B: the outcome reflects patient risk rather than simulator structure
    'B1_max_share_fixed_mechanisms': 0.50,         # share of unplanned events from FIXED_CLASSES
    'B2_max_index_lookup_cv_auc': 0.80,            # mean pooled out-of-fold ROC-AUC of the index lookup
}
# Riley et al. (2020) assumptions, as in synthea_pilot_1000.md section 7
RILEY = {'r2_cs_share_of_max': 0.15, 'shrinkage': 0.9, 'nagelkerke_optimism': 0.05, 'risk_margin': 0.05}
# Stage 2 (10,000 patients) is generated if, at 5,000, tier A fails and the point projection of events at
# 10,000 patients reaches A1, or if an unclassified mechanism appeared.
STAGE2_RULE = 'tier A fails at 5,000 and projected events at 10,000 >= A1, or unclassified mechanisms'

# ---- leakage audit
UNIVARIATE_AUC_FLAG = 0.90                         # a single predictor ranking the outcome this well is inspected
TRUNCATION_SAMPLE_PER_BATCH = 40                   # random patients per batch, plus every patient with a positive
SAMPLE_SEED = 42

# ---- models (step 2). Pre-specified configurations from the UCI grids, deliberately untuned: with ~100 events,
# tuning on the same folds would add optimism.
REPEAT_SEEDS = (42, 43, 44, 45, 46)
FOLDS = 5
THRESHOLD = 0.5                                    # class-weighted models: the balanced operating point (as UCI)
RARE_LEVEL_MIN_COUNT = 20                          # one-hot levels rarer than this in the training part -> infrequent
N_JOBS = 2
ALGORITHMS = um.ALGORITHMS
MODEL_PARAMS = {
    'logistic_regression': {'C': 0.1},
    'random_forest': {'n_estimators': 300, 'max_depth': 10, 'min_samples_leaf': 5},
    'xgboost': {'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.05},
}
# Descriptors of the index episode itself (its identity, pathway and in-stay activity). Removing them leaves
# patient-level history: demographics, prior utilisation, comorbidity, labs and medications before discharge.
INDEX_EPISODE_FEATURES = ['length_of_stay_days', 'index_encounter_count', 'index_icu_stay', 'admitted_via_emergency',
                          'index_type_code', 'index_reason_code', 'index_planned_category',
                          'conditions_recorded_during_stay', 'observations_during_stay', 'medication_requests_during_stay']
FEATURE_SETS = {'full': list(FEATURES),
                'patient_history_only': [c for c in FEATURES if c not in INDEX_EPISODE_FEATURES]}
# Heavy-tailed counts: log1p before scaling for Logistic Regression (as the UCI visit counts)
COUNT_FEATURES = [c for c in FEATURES if c.startswith(('prior_', 'active_', 'conditions_', 'lab_', 'observations_',
                                                       'medication_requests_', 'distinct_'))] + ['index_encounter_count']
LOOKUP_KEY = ['index_planned_category', 'index_type_code', 'index_reason_code']
BOOTSTRAP_REPLICATES = 1000
WITHIN_GROUP_MIN_CLASS = 10
METRICS = ('accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc')
LABELS = {'majority': 'Prevalence baseline', 'index_lookup': 'Index-admission lookup',
          'logistic_regression': 'Logistic Regression', 'random_forest': 'Random Forest', 'xgboost': 'XGBoost'}


# --------------------------------------------------------------------------- loading

def run_name(seed):
    return RUN_NAME.format(seed=seed)


def bundle_index(fhir_dir):
    """Patient id -> bundle path. Synthea names patient bundles <Given>_<Family>_<Patient.id>.json."""
    return {path.stem.rsplit('_', 1)[-1]: path for path in sorted(Path(fhir_dir).glob('*.json'))
            if not path.name.startswith(('hospitalInformation', 'practitionerInformation'))}


def read_report_patients(path):
    """(exported, alive, deceased) from the reference analysis report."""
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('Patients ') and 'alive' in line:
            total, rest = line.split(':', 1)[1].split('(')
            alive, deceased = (int(part.split()[0]) for part in rest.split(','))
            return int(total), alive, deceased
    raise ValueError(f'no patient line in {path}')


def load_batch(seed, raw_dir):
    """The eligible index rows of one batch (features + reference displays) and the batch facts."""
    run = run_name(seed)
    analysis_dir, feature_dir = PROCESSED_DIR / run, PROCESSED_DIR / 'ml' / run
    analysis = pd.read_csv(analysis_dir / 'readmission_analysis.csv', keep_default_na=False, dtype=str)
    text_columns = {c: str for c in [*features_pipeline.METADATA_COLUMNS, *CATEGORICAL,
                                     'outcome_next_admission_planned_category']}
    rows = pd.read_csv(feature_dir / 'readmission_features.csv', keep_default_na=False, na_values=[''], dtype=text_columns)
    rows['outcome_next_admission_planned_category'] = rows['outcome_next_admission_planned_category'].fillna('')
    eligible = analysis[analysis['index_eligible'] == '1']
    displays = eligible[['patient_id', 'encounter_id', 'admission_type', 'admission_reason', 'next_unplanned_admission_type',
                         'next_unplanned_admission_reason', 'readmitted_30d_unplanned']].rename(
        columns=lambda c: f'ref_{c}')
    rows = rows.merge(displays, left_on=['patient_fhir_id', 'index_encounter_fhir_id'],
                      right_on=['ref_patient_id', 'ref_encounter_id'], how='left', validate='one_to_one')
    if rows['ref_patient_id'].isna().any() or (rows['ref_readmitted_30d_unplanned'].astype(int) != rows[TARGET]).any():
        raise ValueError(f'seed {seed}: feature rows and reference analysis disagree')
    rows.insert(0, 'batch_seed', seed)

    feature_report = json.loads((feature_dir / 'readmission_features.report.json').read_text(encoding='utf-8'))
    exported, alive, deceased = read_report_patients(analysis_dir / 'readmission_analysis.report.txt')
    run_dir = Path(raw_dir) / run
    meta = reference.read_run_metadata(run_dir / 'fhir') or {}
    generation = reference.read_generation_manifest(run_dir / 'fhir')
    patients = sorted(bundle_index(run_dir / 'fhir')) if (run_dir / 'fhir').exists() else []
    facts = {
        'seed': seed, 'run': run,
        'patients_exported': exported, 'patients_alive': alive, 'patients_deceased': deceased,
        'patient_bundles_listed': len(patients),
        'patients_with_acute_episode': int(analysis['patient_id'].nunique()),
        'acute_episodes': len(analysis),
        'excluded_episodes': dict(Counter(analysis.loc[analysis['index_eligible'] != '1', 'exclusion_reason'])),
        'index_rows': len(rows), 'index_patients': int(rows['patient_fhir_id'].nunique()),
        'unplanned_events': int(rows[TARGET].sum()), 'all_cause_events': int(rows[ALL_CAUSE].sum()),
        'feature_csv_sha256': feature_report.get('csv_sha256'),
        'reference_agreement': feature_report.get('reference_agreement'),
        'synthea_run_seconds': meta.get('runTimeInSeconds'), 'synthea_patient_count': meta.get('patientCount'),
        'thread_pool_size': generation.get('thread_pool_size'), 'java_max_heap': generation.get('java_max_heap'),
        'generation_started': generation.get('started'), 'generation_finished': generation.get('finished'),
    }
    return {'rows': rows, 'facts': facts, 'patients': patients}


def load_stage(seeds, raw_dir):
    batches = [load_batch(seed, raw_dir) for seed in seeds]
    seen = Counter(p for b in batches for p in b['patients'])
    duplicated = [p for p, k in seen.items() if k > 1]
    if duplicated:
        raise ValueError(f'{len(duplicated)} patient ids occur in more than one batch')
    df = pd.concat([b['rows'] for b in batches], ignore_index=True)
    if df['patient_fhir_id'].duplicated().any() and df.groupby('patient_fhir_id')['batch_seed'].nunique().max() > 1:
        raise ValueError('a patient has rows in two batches')
    return annotate(df), batches


def index_group(planned, reason):
    if planned != 'none':
        return 'planned'
    return INDEX_GROUPS.get(reason, 'other_unplanned')


def mechanism(next_type, next_reason):
    """The module path that produced an unplanned readmission, identified by the readmission episode."""
    if next_reason == CABG_HISTORY and next_type == 'Admission to ward (procedure)':
        return 'post_cabg_ward_readmission'
    if next_reason == 'Chronic congestive heart failure (disorder)':
        return 'chf_flare'
    if next_reason.startswith('Abnormal findings diagnostic imaging heart'):
        return 'staged_cabg_workup'
    return 'unclassified'


def annotate(df):
    df = df.copy()
    df['index_group'] = [index_group(p, r) for p, r in zip(df['index_planned_category'], df['index_reason_code'])]
    df['mechanism'] = [mechanism(t, r) if y else '' for t, r, y in
                       zip(df['ref_next_unplanned_admission_type'], df['ref_next_unplanned_admission_reason'], df[TARGET])]
    df['mechanism_class'] = [MECHANISMS.get(m, {}).get('class', 'unclassified') if m else '' for m in df['mechanism']]
    df['lookup_key'] = df[LOOKUP_KEY].agg('|'.join, axis=1)
    df['admission_year'] = df['admission_datetime'].str[:4].astype(int)
    return df


# --------------------------------------------------------------------------- statistics helpers

def clopper_pearson(k, n, alpha=0.05):
    low = stats.beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    high = stats.beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return [float(low), float(high)]


def rate(k, n):
    return {'events': int(k), 'rows': int(n), 'rate': k / n if n else None, 'ci95': clopper_pearson(k, n) if n else None}


def riley_minimum(prevalence, parameters, r2_share=RILEY['r2_cs_share_of_max'], shrinkage=RILEY['shrinkage'],
                  optimism=RILEY['nagelkerke_optimism'], margin=RILEY['risk_margin']):
    """Minimum development sample size for a binary-outcome prediction model (Riley et al., BMJ 2020, criteria 1-3)."""
    max_r2 = 1 - (prevalence ** prevalence * (1 - prevalence) ** (1 - prevalence)) ** 2
    r2 = r2_share * max_r2
    n1 = parameters / ((shrinkage - 1) * math.log(1 - r2 / shrinkage))
    s2 = r2 / (r2 + optimism * max_r2)
    n2 = parameters / ((s2 - 1) * math.log(1 - r2 / s2))
    n3 = (1.96 / margin) ** 2 * prevalence * (1 - prevalence)
    rows = math.ceil(max(n1, n2, n3))
    return {'parameters': parameters, 'rows': rows, 'events': math.ceil(rows * prevalence),
            'criterion_rows': [round(n1), round(n2), round(n3)], 'anticipated_r2_cs': r2, 'max_r2_cs': max_r2}


def cv_folds(df, seed):
    """Patient-grouped, outcome-stratified fold number of every row (StratifiedGroupKFold, shuffled with seed)."""
    folds = np.full(len(df), -1)
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    for fold, (_, test) in enumerate(splitter.split(df, df[TARGET], df[GROUP])):
        folds[test] = fold
    groups = df[GROUP].to_numpy()
    for fold in range(FOLDS):
        if set(groups[folds == fold]) & set(groups[folds != fold]):
            raise AssertionError('a patient is in a test fold and in its training part')
    return folds


def lookup_scores(train, test, key='lookup_key'):
    """Positive rate of the index admission's (category, type, reason) in the training part; unseen -> prevalence."""
    rates = train.groupby(key)[TARGET].mean()
    return test[key].map(rates).fillna(train[TARGET].mean()).to_numpy(dtype=float)


def auc_or_none(y, scores):
    y = np.asarray(y)
    return float(roc_auc_score(y, scores)) if 0 < y.sum() < len(y) else None


def hanley_ci(area, positives, negatives):
    se = uv.hanley_mcneil_se(area, positives, negatives)
    return [max(0.0, area - 1.96 * se), min(1.0, area + 1.96 * se)]


# --------------------------------------------------------------------------- describe

def volume_and_labels(df, batches):
    facts = [b['facts'] for b in batches]
    events = df[df[TARGET] == 1]
    per_patient = Counter(events['patient_fhir_id'])
    all_cause = df[df[ALL_CAUSE] == 1]
    return {
        'patients_exported': sum(f['patients_exported'] for f in facts),
        'patients_alive': sum(f['patients_alive'] for f in facts),
        'patients_deceased': sum(f['patients_deceased'] for f in facts),
        'patients_with_acute_episode': sum(f['patients_with_acute_episode'] for f in facts),
        'acute_episodes': sum(f['acute_episodes'] for f in facts),
        'excluded_episodes': dict(sum((Counter(f['excluded_episodes']) for f in facts), Counter())),
        'index_rows': len(df), 'index_patients': int(df['patient_fhir_id'].nunique()),
        'rows_per_patient': {'median': float(df.groupby('patient_fhir_id').size().median()),
                             'max': int(df.groupby('patient_fhir_id').size().max())},
        'unplanned': {**rate(len(events), len(df)), 'patients_with_event': len(per_patient),
                      'max_events_per_patient': max(per_patient.values(), default=0),
                      'max_single_patient_share': max(per_patient.values(), default=0) / len(events) if len(events) else None},
        'all_cause': {**rate(len(all_cause), len(df)), 'patients_with_event': int(all_cause['patient_fhir_id'].nunique()),
                      'by_next_admission_category': dict(Counter(all_cause['outcome_next_admission_planned_category']
                                                                 .replace('', 'unplanned')))},
        'class_distribution': {'negative': int((df[TARGET] == 0).sum()), 'positive': int(df[TARGET].sum()),
                               'negatives_per_positive': float((df[TARGET] == 0).sum() / max(1, df[TARGET].sum()))},
        'died_within_30d_competing': int(df['outcome_died_within_30d'].sum()),
        'pediatric_rows_under_18': int((df['age_at_discharge_years'] < 18).sum()),
    }


def seed_replication(df, batches):
    """Unplanned rate per independent batch and a Monte Carlo test that the batches share one rate."""
    table = []
    for b in batches:
        rows = df[df['batch_seed'] == b['facts']['seed']]
        table.append({'seed': b['facts']['seed'], 'patients_exported': b['facts']['patients_exported'],
                      **rate(int(rows[TARGET].sum()), len(rows)),
                      'events_per_1000_patients': 1000 * rows[TARGET].sum() / b['facts']['patients_exported'],
                      'all_cause_events': int(rows[ALL_CAUSE].sum())})
    observed = np.array([t['events'] for t in table])
    sizes = np.array([t['rows'] for t in table])
    expected = sizes * observed.sum() / sizes.sum()

    def chi2(counts):
        return float(((counts - expected) ** 2 / np.where(expected > 0, expected, 1)).sum())
    rng = np.random.default_rng(SAMPLE_SEED)
    # Under H0 the events are a random subset of all rows: multivariate hypergeometric over batches.
    simulated = rng.multivariate_hypergeometric(sizes, int(observed.sum()), size=20000)
    statistic = chi2(observed)
    p_value = float((np.array([chi2(s) for s in simulated]) >= statistic - 1e-12).mean())
    return {'batches': table, 'homogeneity_chi2': statistic, 'homogeneity_monte_carlo_p': p_value,
            'events_per_1000_patients_range': [float(min(t['events_per_1000_patients'] for t in table)),
                                               float(max(t['events_per_1000_patients'] for t in table))]}


def mechanisms(df):
    events = df[df[TARGET] == 1]
    counts = Counter(events['mechanism'])
    unclassified = events[events['mechanism'] == 'unclassified']
    fixed = int(events['mechanism_class'].isin(FIXED_CLASSES).sum())
    return {
        'by_mechanism': {m: {'events': counts.get(m, 0), 'share': counts.get(m, 0) / len(events) if len(events) else None,
                             **MECHANISMS[m]} for m in MECHANISMS},
        'unclassified': {'events': len(unclassified),
                         'readmissions': [{'type': t, 'reason': r, 'events': int(k)} for (t, r), k in Counter(
                             zip(unclassified['ref_next_unplanned_admission_type'],
                                 unclassified['ref_next_unplanned_admission_reason'])).most_common()]},
        'fixed_class_events': fixed, 'fixed_class_share': fixed / len(events) if len(events) else None,
        'mechanism_by_index_group': {f'{g}->{m}': int(k) for (g, m), k in
                                     Counter(zip(events['index_group'], events['mechanism'])).most_common()},
    }


def index_groups(df):
    out = {}
    for group in INDEX_GROUP_ORDER:
        rows = df[df['index_group'] == group]
        out[group] = {**rate(int(rows[TARGET].sum()), len(rows)), 'patients': int(rows['patient_fhir_id'].nunique())}
    keys = df.groupby('lookup_key')[TARGET].agg(['size', 'sum'])
    out['lookup_keys'] = {'distinct': len(keys), 'with_any_event': int((keys['sum'] > 0).sum()),
                          'rows_in_keys_with_event': int(keys.loc[keys['sum'] > 0, 'size'].sum()),
                          'rows_in_keys_without_event': int(keys.loc[keys['sum'] == 0, 'size'].sum())}
    return out


def timing(df):
    events = df[df[TARGET] == 1]
    out = {}
    for name in [*MECHANISMS, 'unclassified']:
        gaps = events.loc[events['mechanism'] == name, 'outcome_days_to_next_unplanned_admission'].to_numpy(dtype=float)
        if not len(gaps):
            continue
        entry = {'n': len(gaps), 'min': float(gaps.min()), 'median': float(np.median(gaps)), 'max': float(gaps.max()),
                 'whole_day_share': float(np.mean(np.abs(gaps - np.round(gaps)) < 0.01))}
        if name == 'post_cabg_ward_readmission' and len(gaps) >= 5:
            test = stats.kstest(gaps, stats.uniform(loc=1, scale=29).cdf)
            entry['ks_vs_uniform_1_30'] = {'statistic': float(test.statistic), 'p_value': float(test.pvalue)}
        out[name] = entry
    gaps = events['outcome_days_to_next_unplanned_admission'].to_numpy(dtype=float)
    out['histogram_5_day_bins'] = {f'{lo}-{lo + 5}': int(((gaps > lo) & (gaps <= lo + 5)).sum()) for lo in range(0, 30, 5)}
    out['by_decade'] = {f'{d}s': rate(int(g[TARGET].sum()), len(g)) for d, g in df.groupby(df['admission_year'] // 10 * 10)}
    return out


ATTRIBUTES = ('age_at_discharge_years', 'charlson_index', 'length_of_stay_days', 'prior_acute_admissions_365d',
              'active_conditions_at_discharge', 'latest_systolic_bp', 'admission_year')


def attribute_dependence(df):
    """Within index groups with enough events: do patient attributes differ between readmitted and not?"""
    out = {}
    for group in ('cabg_pathway', 'chf', 'mi'):
        rows = df[df['index_group'] == group]
        positives, negatives = rows[rows[TARGET] == 1], rows[rows[TARGET] == 0]
        if len(positives) < WITHIN_GROUP_MIN_CLASS or len(negatives) < WITHIN_GROUP_MIN_CLASS:
            out[group] = {'events': len(positives), 'rows': len(rows), 'tested': False}
            continue
        tests = []
        for name in ATTRIBUTES:
            a, b = positives[name].dropna(), negatives[name].dropna()
            if len(a) and len(b):
                test = stats.mannwhitneyu(a, b, alternative='two-sided')
                tests.append({'attribute': name, 'median_readmitted': float(a.median()),
                              'median_not_readmitted': float(b.median()), 'p_value': float(test.pvalue)})
        table = [[int((positives['gender_female'] == 1).sum()), int((positives['gender_female'] == 0).sum())],
                 [int((negatives['gender_female'] == 1).sum()), int((negatives['gender_female'] == 0).sum())]]
        tests.append({'attribute': 'gender_female', 'share_readmitted': float(positives['gender_female'].mean()),
                      'share_not_readmitted': float(negatives['gender_female'].mean()),
                      'p_value': float(stats.fisher_exact(table)[1])})
        # Holm adjustment within the group
        order = np.argsort([t['p_value'] for t in tests])
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (len(tests) - rank) * tests[i]['p_value']))
            tests[i]['p_holm'] = running
        out[group] = {'events': len(positives), 'rows': len(rows), 'tested': True, 'tests': tests}
    return out


def feature_availability(df):
    missing = {c: float(df[c].isna().mean()) for c in FEATURES if df[c].isna().any()}
    missing_positive = {c: float(df.loc[df[TARGET] == 1, c].isna().mean()) for c in missing}
    charlson = {c: {str(seed): float(g[c].mean()) for seed, g in df.groupby('batch_seed')}
                for c in FEATURES if c.startswith('cci_')}
    return {'missing_share': missing, 'missing_share_positives': missing_positive,
            'rows_without_missing': int(df[FEATURES].notna().all(axis=1).sum()),
            'charlson_prevalence_by_batch': charlson}


def cohort_variants(df):
    adult = df['age_at_discharge_years'] >= 18
    unplanned_index = df['index_planned_category'] == 'none'
    cardiac = df['index_group'].isin(['cabg_pathway', 'chf', 'mi'])
    variants = {'primary (reference definition)': np.ones(len(df), bool), 'adults (>= 18 y)': adult,
                'unplanned index admissions': unplanned_index, 'adults, unplanned index (CMS-like)': adult & unplanned_index,
                'cardiac index (CABG pathway, CHF, MI)': cardiac}
    return {name: {**rate(int(df.loc[mask, TARGET].sum()), int(mask.sum())),
                   'patients_with_event': int(df.loc[mask & (df[TARGET] == 1), 'patient_fhir_id'].nunique())}
            for name, mask in variants.items()}


def statistical(df):
    n, events = len(df), int(df[TARGET].sum())
    prevalence = events / n
    design = preprocessor('xgboost', FEATURES).fit(df[FEATURES], df[TARGET])
    encoded = len(design.get_feature_names_out())
    fold_events = {}
    for seed in REPEAT_SEEDS:
        folds = cv_folds(df, seed)
        fold_events[str(seed)] = [int(df.loc[folds == f, TARGET].sum()) for f in range(FOLDS)]
    minimum = min(min(v) for v in fold_events.values())
    return {
        'rows': n, 'events': events, 'prevalence': prevalence,
        'predictor_columns': len(FEATURES), 'encoded_parameters_full_model': encoded,
        'events_per_predictor_column': events / len(FEATURES), 'events_per_encoded_parameter': events / encoded,
        'riley': {str(p): riley_minimum(prevalence, p) for p in sorted({10, 20, len(FEATURES), encoded})},
        'events_per_test_fold': fold_events, 'min_events_per_test_fold': minimum,
        'auc_se_at_0_75': {'smallest_test_fold': uv.hanley_mcneil_se(0.75, minimum, n / FOLDS - minimum) if minimum else None,
                           'pooled': uv.hanley_mcneil_se(0.75, events, n - events) if events else None},
    }


def lookup_baseline(df):
    """In-sample and patient-grouped cross-validated ROC-AUC of the index lookup (and of the 5 index groups)."""
    out = {}
    for name, key in (('category_type_reason', 'lookup_key'), ('index_group', 'index_group')):
        in_sample = df[key].map(df.groupby(key)[TARGET].mean())
        pooled = []
        for seed in REPEAT_SEEDS:
            folds = cv_folds(df, seed)
            scores = np.empty(len(df))
            for fold in range(FOLDS):
                scores[folds == fold] = lookup_scores(df[folds != fold], df[folds == fold], key)
            pooled.append(auc_or_none(df[TARGET], scores))
        out[name] = {'in_sample_auc': auc_or_none(df[TARGET], in_sample),
                     'cv_pooled_auc_per_repeat': pooled, 'cv_pooled_auc_mean': float(np.mean(pooled))}
    return out


def univariate_screen(df):
    """In-sample ROC-AUC of every single predictor (numeric: its value; categorical: its level's positive rate)."""
    y = df[TARGET].to_numpy()
    out = {}
    for name in FEATURES:
        if name in CATEGORICAL:
            scores = df[name].map(df.groupby(name)[TARGET].mean()).to_numpy(dtype=float)
            known = np.ones(len(df), bool)
        else:
            scores = df[name].to_numpy(dtype=float)
            known = ~np.isnan(scores)
        area = auc_or_none(y[known], scores[known])
        if area is not None:
            out[name] = {'auc': area, 'separation': abs(area - 0.5) + 0.5, 'rows_with_value': int(known.sum())}
    flagged = {k: v for k, v in out.items() if v['separation'] >= UNIVARIATE_AUC_FLAG}
    return {'top10': dict(sorted(out.items(), key=lambda kv: -kv[1]['separation'])[:10]), 'flagged': flagged}


def truncated_record(record, t):
    """The patient record as it was known at time t: facts after t are removed, an abatement after t is
    unknown, an encounter still running at t ends at t, and a later death is unknown."""
    patient = record.patient
    known = clinical_records.PatientRecord(dataclasses.replace(
        patient, deceased=patient.deceased if patient.deceased is not None and patient.deceased <= t else None))
    known.encounters = [dataclasses.replace(e, end=min(e.end, t) if e.end is not None else None)
                        for e in record.encounters if e.start <= t]
    known.conditions = [dataclasses.replace(c, abatement=c.abatement if c.abatement is not None and c.abatement <= t else None)
                        for c in record.conditions if features_pipeline.known_at(c) <= t]
    known.observations = [o for o in record.observations if o.effective <= t]
    known.measurements = [m for m in record.measurements if m.effective <= t]
    known.medication_requests = [m for m in record.medication_requests if m.authored_on <= t]
    return known.sort()


def cell(value):
    """A feature value as readmission_features.to_csv writes it."""
    return '' if value is None else str(value)


def truncation_features(record, encounter_id, discharge):
    """Features of one index episode recomputed from the record truncated at its discharge."""
    known = truncated_record(record, discharge)
    acute = [e for e in features_pipeline.reference_encounters(known) if e.is_acute_inpatient]
    episodes = reference.build_episodes(acute, features_pipeline.TRANSFER_GAP)
    episode = next(ep for ep in episodes if ep.first.id == encounter_id)
    if abs((episode.end - discharge).total_seconds()) >= 1:
        raise AssertionError(f'{encounter_id}: episode end changed by truncation')
    return features_pipeline.episode_features(known, features_pipeline.Timeline(known), episode, episodes)


def truncation_test(df, batches, raw_dir, per_batch=TRUNCATION_SAMPLE_PER_BATCH):
    """Empirical leakage test on raw bundles: for sampled patients, every index row's features (1) are reproduced
    from the raw bundle and (2) are unchanged when everything after the index discharge is removed."""
    rng = np.random.default_rng(SAMPLE_SEED)
    checked = rows_checked = reproduced_mismatch = truncation_mismatch = 0
    differing = Counter()
    for b in batches:
        seed = b['facts']['seed']
        run_dir = Path(raw_dir) / run_name(seed) / 'fhir'
        csv_rows = pd.read_csv(PROCESSED_DIR / 'ml' / run_name(seed) / 'readmission_features.csv', dtype=str,
                               keep_default_na=False)
        rows = df[df['batch_seed'] == seed]
        positive = sorted(rows.loc[(rows[TARGET] == 1) | (rows[ALL_CAUSE] == 1), 'patient_fhir_id'].unique())
        others = sorted(set(rows['patient_fhir_id']) - set(positive))
        sample = positive + list(rng.choice(others, size=min(per_batch, len(others)), replace=False))
        bundles = bundle_index(run_dir)
        meta = reference.read_run_metadata(run_dir) or {}
        data_end, _, history_cutoff = reference.analysis_window(meta)
        for patient_id in sample:
            record = clinical_records.read_fhir_bundle(bundles[patient_id])
            stored = csv_rows[csv_rows['patient_fhir_id'] == patient_id].set_index('index_encounter_fhir_id')
            recomputed = {r['index_encounter_fhir_id']: r for r in
                          features_pipeline.index_rows(record, data_end, history_cutoff)}
            checked += 1
            for encounter_id, row in recomputed.items():
                rows_checked += 1
                if any(cell(row[c]) != stored.loc[encounter_id, c] for c in FEATURES):
                    reproduced_mismatch += 1
                discharge = datetime.strptime(row['discharge_datetime'], '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)
                known = truncation_features(record, encounter_id, discharge)
                bad = [c for c in FEATURES if cell(known[c]) != cell(row[c])]
                truncation_mismatch += bool(bad)
                differing.update(bad)
    return {'patients_checked': checked, 'index_rows_checked': rows_checked,
            'rows_not_reproduced_from_raw': reproduced_mismatch,
            'rows_changed_by_truncation_at_discharge': truncation_mismatch, 'features_changed': dict(differing)}


def leakage_audit(df, batches, raw_dir, per_batch):
    roles = json.loads((PROCESSED_DIR / 'ml' / run_name(batches[0]['facts']['seed']) /
                        'readmission_features.columns.json').read_text(encoding='utf-8'))
    not_predictors = set(roles['metadata']) | set(roles['targets']) | set(roles['outcome_audit_never_a_predictor'])
    positives = df[df[TARGET] == 1]
    out = {
        'predictors_disjoint_from_ids_targets_outcomes': not (set(roles['features']) & not_predictors),
        'predictors_equal_validated_feature_list': roles['features'] == list(FEATURES),
        'reference_agreement_all_batches': all((b['facts']['reference_agreement'] or {}).get('agree') for b in batches),
        'patient_ids_unique_across_batches': True,   # load_stage raises otherwise
        'min_days_to_unplanned_readmission': float(positives['outcome_days_to_next_unplanned_admission'].min())
        if len(positives) else None,
        'univariate_screen': univariate_screen(df),
    }
    started = time.perf_counter()
    out['truncation_test'] = truncation_test(df, batches, raw_dir, per_batch)
    out['truncation_test']['seconds'] = round(time.perf_counter() - started, 1)
    return out


def evaluate_criteria(volume, mech, stat, lookup):
    unplanned = volume['unplanned']
    riley = riley_minimum(stat['prevalence'], CRITERIA['A5_riley_parameters'])
    tier_a = {
        'A1': {'value': unplanned['events'], 'threshold': f">= {CRITERIA['A1_min_unplanned_events']}",
               'pass': unplanned['events'] >= CRITERIA['A1_min_unplanned_events']},
        'A2': {'value': unplanned['patients_with_event'], 'threshold': f">= {CRITERIA['A2_min_patients_with_event']}",
               'pass': unplanned['patients_with_event'] >= CRITERIA['A2_min_patients_with_event']},
        'A3': {'value': unplanned['max_single_patient_share'], 'threshold': f"<= {CRITERIA['A3_max_single_patient_event_share']}",
               'pass': unplanned['max_single_patient_share'] is not None
               and unplanned['max_single_patient_share'] <= CRITERIA['A3_max_single_patient_event_share']},
        'A4': {'value': stat['min_events_per_test_fold'], 'threshold': f">= {CRITERIA['A4_min_events_per_test_fold']}",
               'pass': stat['min_events_per_test_fold'] >= CRITERIA['A4_min_events_per_test_fold']},
        'A5': {'value': {'rows': stat['rows'], 'events': stat['events']},
               'threshold': f"Riley minimum for {CRITERIA['A5_riley_parameters']} parameters: {riley['rows']} rows / {riley['events']} events",
               'pass': stat['rows'] >= riley['rows']},
    }
    tier_b = {
        'B1': {'value': mech['fixed_class_share'], 'threshold': f"<= {CRITERIA['B1_max_share_fixed_mechanisms']}",
               'pass': mech['fixed_class_share'] is not None and mech['fixed_class_share'] <= CRITERIA['B1_max_share_fixed_mechanisms']},
        'B2': {'value': lookup['category_type_reason']['cv_pooled_auc_mean'],
               'threshold': f"< {CRITERIA['B2_max_index_lookup_cv_auc']}",
               'pass': lookup['category_type_reason']['cv_pooled_auc_mean'] < CRITERIA['B2_max_index_lookup_cv_auc']},
    }
    a_pass, b_pass = all(c['pass'] for c in tier_a.values()), all(c['pass'] for c in tier_b.values())
    decision = ('train and evaluate as readmission risk models' if a_pass and b_pass else
                'train only as a diagnostic experiment on simulator structure (not a risk model)' if a_pass else
                'do not train: not statistically feasible')
    return {'tier_a': tier_a, 'tier_b': tier_b, 'tier_a_pass': a_pass, 'tier_b_pass': b_pass, 'decision': decision}


def projection(volume, mech, target_patients=10000):
    """Point and Poisson 95% projection of unplanned events for a population of target_patients living patients."""
    alive, events = volume['patients_alive'], volume['unplanned']['events']
    factor = target_patients / alive
    low, high = (stats.chi2.ppf(0.025, 2 * events) / 2 if events else 0.0), stats.chi2.ppf(0.975, 2 * (events + 1)) / 2
    return {'target_living_patients': target_patients, 'projected_events': events * factor,
            'projected_events_ci95': [low * factor, high * factor],
            'meets_A1_at_point_estimate': events * factor >= CRITERIA['A1_min_unplanned_events'],
            'unclassified_mechanisms_present': mech['unclassified']['events'] > 0}


def describe(stage, raw_dir, per_batch=TRUNCATION_SAMPLE_PER_BATCH, out_root=RESULTS_DIR):
    started = time.perf_counter()
    seeds = STAGES[stage]
    df, batches = load_stage(seeds, raw_dir)
    volume = volume_and_labels(df, batches)
    mech = mechanisms(df)
    stat = statistical(df)
    lookup = lookup_baseline(df)
    result = {
        'stage': stage, 'seeds': list(seeds), 'created_utc': now(),
        'batches': [b['facts'] for b in batches],
        'volume_and_labels': volume,
        'seed_replication': seed_replication(df, batches),
        'mechanisms': mech, 'index_groups': index_groups(df), 'timing': timing(df),
        'attribute_dependence': attribute_dependence(df),
        'feature_availability': feature_availability(df),
        'cohort_variants': cohort_variants(df),
        'statistical_suitability': stat, 'index_lookup_baseline': lookup,
        'leakage_audit': leakage_audit(df, batches, raw_dir, per_batch),
    }
    result['criteria'] = evaluate_criteria(volume, mech, stat, lookup)
    result['projection_10000'] = projection(volume, mech)
    result['seconds'] = round(time.perf_counter() - started, 1)
    out_dir = out_root / stage
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / 'dataset.json', result)
    figure_events(df, result, out_dir)
    print(json.dumps({'stage': stage, 'rows': volume['index_rows'], 'unplanned': volume['unplanned'],
                      'criteria': {k: v['pass'] for t in ('tier_a', 'tier_b') for k, v in result['criteria'][t].items()},
                      'decision': result['criteria']['decision']}, indent=2, default=_json))
    return result


# --------------------------------------------------------------------------- models

def preprocessor(algorithm, columns):
    numeric = [c for c in columns if c not in CATEGORICAL]
    categorical = [c for c in columns if c in CATEGORICAL]
    if algorithm == 'logistic_regression':
        counts = [c for c in numeric if c in COUNT_FEATURES]
        others = [c for c in numeric if c not in COUNT_FEATURES]
        transformers = [
            ('counts', Pipeline([('impute', SimpleImputer(strategy='median')),
                                 ('log1p', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
                                 ('scale', StandardScaler())]), counts),
            ('numeric', Pipeline([('impute', SimpleImputer(strategy='median', add_indicator=True)),
                                  ('scale', StandardScaler())]), others),
        ]
    else:
        transformers = [('numeric', SimpleImputer(strategy='median', add_indicator=True), numeric)]
    if categorical:
        transformers.append(('categorical', OneHotEncoder(handle_unknown='infrequent_if_exist', sparse_output=False,
                                                          min_frequency=RARE_LEVEL_MIN_COUNT), categorical))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def build_model(algorithm, columns, y_train):
    """Preprocessing + classifier, everything learned is fitted on the training part only."""
    params = MODEL_PARAMS[algorithm]
    if algorithm == 'logistic_regression':
        model = LogisticRegression(**params, class_weight='balanced', max_iter=5000)
    elif algorithm == 'random_forest':
        model = RandomForestClassifier(**params, max_features='sqrt', class_weight='balanced', n_jobs=N_JOBS,
                                       random_state=um.SEED)
    elif algorithm == 'xgboost':
        model = XGBClassifier(**params, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=um.positive_weight(y_train),
                              tree_method='hist', eval_metric='logloss', n_jobs=N_JOBS, random_state=um.SEED)
    else:
        raise ValueError(algorithm)
    return Pipeline([('preprocess', preprocessor(algorithm, columns)), ('model', model)])


def threshold_metrics(y, scores, threshold):
    predicted = (np.asarray(scores) >= threshold).astype(int)
    return {'accuracy': accuracy_score(y, predicted), 'precision': precision_score(y, predicted, zero_division=0),
            'recall': recall_score(y, predicted, zero_division=0), 'f1': f1_score(y, predicted, zero_division=0),
            'flagged_share': float(predicted.mean())}


def fold_metrics(y, scores, threshold):
    return {**threshold_metrics(y, scores, threshold), 'roc_auc': float(roc_auc_score(y, scores)),
            'pr_auc': float(average_precision_score(y, scores)), 'positives': int(np.sum(y)), 'rows': int(len(y))}


def summarise(per_fold):
    return {m: {'mean': float(np.mean([f[m] for f in per_fold])), 'sd': float(np.std([f[m] for f in per_fold]))}
            for m in (*METRICS, 'flagged_share')}


def model_names():
    return ['majority', 'index_lookup'] + [f'{a}:{fs}' for fs in FEATURE_SETS for a in ALGORITHMS]


def cross_validate_all(df):
    """Out-of-fold scores of every model on every repeat, and per-fold metrics."""
    y = df[TARGET].to_numpy()
    oof = {(name, seed): np.full(len(df), np.nan) for name in model_names() for seed in REPEAT_SEEDS}
    folds_of = {}
    per_fold = {name: [] for name in model_names()}
    for seed in REPEAT_SEEDS:
        folds = folds_of[seed] = cv_folds(df, seed)
        for fold in range(FOLDS):
            train, test = df[folds != fold], df[folds == fold]
            mask, y_train, y_test = folds == fold, y[folds != fold], y[folds == fold]
            prevalence = y_train.mean()
            scores = {'majority': np.full(len(test), prevalence), 'index_lookup': lookup_scores(train, test)}
            for fs, columns in FEATURE_SETS.items():
                for algorithm in ALGORITHMS:
                    pipeline = build_model(algorithm, columns, y_train).fit(train[columns], y_train)
                    scores[f'{algorithm}:{fs}'] = pipeline.predict_proba(test[columns])[:, 1]
            for name, s in scores.items():
                oof[(name, seed)][mask] = s
                # The lookup is a rate: its balanced operating point is the training prevalence, which is what
                # class weighting moves the 0.5 threshold of the models to.
                threshold = prevalence if name == 'index_lookup' else THRESHOLD
                per_fold[name].append({'repeat': seed, 'fold': fold, **fold_metrics(y_test, s, threshold)})
            print(f'repeat {seed} fold {fold}: ' + ', '.join(
                f'{n} {per_fold[n][-1]["roc_auc"]:.3f}' for n in ('index_lookup', 'xgboost:full', 'xgboost:patient_history_only')),
                flush=True)
    return oof, folds_of, per_fold


def pooled_and_calibration(df, oof, folds_of):
    """Per repeat: pooled out-of-fold ROC-AUC / PR-AUC and calibration (raw and cross-fitted Platt)."""
    y = df[TARGET].to_numpy()
    out = {}
    for name in model_names():
        repeats = []
        for seed in REPEAT_SEEDS:
            scores = oof[(name, seed)]
            entry = {'repeat': seed, 'roc_auc': float(roc_auc_score(y, scores)), 'pr_auc': float(average_precision_score(y, scores)),
                     'calibration_raw': uv.calibration_metrics(y, scores)}
            if name not in ('majority', 'index_lookup'):
                platt = uv.cross_fitted('sigmoid', scores, y, folds_of[seed])
                entry['calibration_platt'] = uv.calibration_metrics(y, platt)
                entry['roc_auc_platt'] = float(roc_auc_score(y, platt))
            repeats.append(entry)
        summary = {k: {'mean': float(np.mean([r[k] for r in repeats])), 'sd': float(np.std([r[k] for r in repeats]))}
                   for k in ('roc_auc', 'pr_auc')}
        for kind in ('calibration_raw', 'calibration_platt'):
            if kind in repeats[0]:
                summary[kind] = {m: float(np.mean([r[kind][m] for r in repeats]))
                                 for m in ('brier', 'brier_skill_score', 'calibration_in_the_large', 'calibration_slope',
                                           'calibration_intercept', 'ece', 'mean_predicted', 'observed_rate')}
        out[name] = {'summary': summary, 'repeats': repeats}
    return out


def cluster_bootstrap(df, oof, seed=REPEAT_SEEDS[0], replicates=BOOTSTRAP_REPLICATES):
    """Patient-cluster bootstrap 95% intervals of the pooled out-of-fold ROC-AUC / PR-AUC of the first repeat,
    and of the differences that answer the research question (model vs lookup, full vs patient history)."""
    y = df[TARGET].to_numpy()
    patients = pd.factorize(df[GROUP])[0]
    rows_of = [np.flatnonzero(patients == p) for p in range(patients.max() + 1)]
    names = model_names()[1:]
    contrasts = [(f'{a}:full', 'index_lookup') for a in ALGORITHMS] + \
                [(f'{a}:full', f'{a}:patient_history_only') for a in ALGORITHMS]
    rng = np.random.default_rng(SAMPLE_SEED)
    samples = {('roc_auc', n): [] for n in names} | {('pr_auc', n): [] for n in names}
    deltas = {c: [] for c in contrasts}
    for _ in range(replicates):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(rows_of), len(rows_of))])
        if not 0 < y[idx].sum() < len(idx):
            continue
        aucs = {n: roc_auc_score(y[idx], oof[(n, seed)][idx]) for n in names}
        for n in names:
            samples[('roc_auc', n)].append(aucs[n])
            samples[('pr_auc', n)].append(average_precision_score(y[idx], oof[(n, seed)][idx]))
        for a, b in contrasts:
            deltas[(a, b)].append(aucs[a] - aucs[b])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {'repeat': seed, 'replicates': replicates,
            'roc_auc_ci95': {n: ci(samples[('roc_auc', n)]) for n in names},
            'pr_auc_ci95': {n: ci(samples[('pr_auc', n)]) for n in names},
            'roc_auc_difference': {f'{a} - {b}': {'mean': float(np.mean(v)), 'ci95': ci(v)} for (a, b), v in deltas.items()}}


def within_groups(df, oof, seed=REPEAT_SEEDS[0]):
    """ROC-AUC inside each index group (first repeat's out-of-fold scores): can the models rank patients whose
    index admission belongs to the same module path?"""
    y = df[TARGET].to_numpy()
    out = {}
    for group in INDEX_GROUP_ORDER:
        mask = (df['index_group'] == group).to_numpy()
        positives, negatives = int(y[mask].sum()), int((1 - y[mask]).sum())
        entry = {'rows': int(mask.sum()), 'events': positives}
        if positives >= WITHIN_GROUP_MIN_CLASS and negatives >= WITHIN_GROUP_MIN_CLASS:
            for name in ['index_lookup'] + [f'{a}:full' for a in ALGORITHMS]:
                area = float(roc_auc_score(y[mask], oof[(name, seed)][mask]))
                entry[name] = {'roc_auc': area, 'ci95_hanley_mcneil': hanley_ci(area, positives, negatives)}
        out[group] = entry
    return out


def interpretation(df):
    """Most influential predictors of the full XGBoost and Logistic Regression fitted on all rows. Associations only."""
    y = df[TARGET].to_numpy()
    out = {}
    for algorithm in ('xgboost', 'logistic_regression'):
        pipeline = build_model(algorithm, FEATURES, y).fit(df[FEATURES], y)
        names = list(pipeline.named_steps['preprocess'].get_feature_names_out())
        model = pipeline.named_steps['model']
        values = model.feature_importances_ if algorithm == 'xgboost' else model.coef_[0]
        by_original = Counter()
        for name, value in zip(names, values):
            original = um.encoded_to_original(name.removeprefix('missingindicator_'), CATEGORICAL)
            by_original[original] += float(value) if algorithm == 'xgboost' else abs(float(value))
        order = np.argsort(-np.abs(values))[:12]
        out[algorithm] = {'kind': 'gain importance' if algorithm == 'xgboost' else 'absolute coefficient (log-odds)',
                          'top_encoded': [{'feature': names[i], 'value': float(values[i])} for i in order],
                          'by_original_predictor': [{'feature': k, 'value': v} for k, v in by_original.most_common(12)]}
    return out


def models(stage, raw_dir, out_root=RESULTS_DIR):
    started = time.perf_counter()
    dataset = json.loads((out_root / stage / 'dataset.json').read_text(encoding='utf-8'))
    criteria = dataset['criteria']
    if not criteria['tier_a_pass']:
        sys.exit(f'{stage}: tier A failed ({criteria["decision"]}). Models are not trained, by protocol.')
    mode = 'risk_model' if criteria['tier_b_pass'] else 'diagnostic'
    df, _ = load_stage(STAGES[stage], raw_dir)
    oof, folds_of, per_fold = cross_validate_all(df)
    result = {'stage': stage, 'mode': mode, 'decision': criteria['decision'], 'created_utc': now(),
              'rows': len(df), 'events': int(df[TARGET].sum()), 'patients': int(df[GROUP].nunique()),
              'protocol': {'repeats': REPEAT_SEEDS, 'folds': FOLDS, 'threshold': THRESHOLD, 'models': MODEL_PARAMS,
                           'feature_sets': {k: len(v) for k, v in FEATURE_SETS.items()},
                           'index_episode_features_removed': INDEX_EPISODE_FEATURES},
              'cv': {name: {'summary': summarise(folds), 'per_fold': folds} for name, folds in per_fold.items()}}
    result['pooled'] = pooled_and_calibration(df, oof, folds_of)
    result['bootstrap'] = cluster_bootstrap(df, oof)
    result['within_index_groups'] = within_groups(df, oof)
    result['interpretation'] = interpretation(df)
    result['versions'] = um.versions()
    result['seconds'] = round(time.perf_counter() - started, 1)
    out_dir = out_root / stage
    write_json(out_dir / 'models.json', result)
    frame = df[['batch_seed', 'patient_fhir_id', 'index_encounter_fhir_id', TARGET, 'index_group', 'mechanism']].copy()
    for (name, seed), scores in oof.items():
        if seed == REPEAT_SEEDS[0]:
            frame[f'oof_{name}'] = scores
    frame['cv_fold_repeat_42'] = folds_of[REPEAT_SEEDS[0]]
    frame.to_csv(out_dir / 'oof_predictions_repeat42.csv', index=False)
    figure_models(df, oof, result, out_dir)
    print(json.dumps({n: {m: round(result['cv'][n]['summary'][m]['mean'], 4) for m in METRICS} for n in model_names()},
                     indent=1))
    return result


# --------------------------------------------------------------------------- UCI reference

def uci_reference(out_root=RESULTS_DIR):
    """Out-of-fold scores of the three selected UCI configurations on the 5 predefined patient-grouped folds,
    recomputed read-only to add PR-AUC and calibration. Checks that the saved CV ROC-AUC is reproduced."""
    started = time.perf_counter()
    saved = json.loads((um.RESULTS_DIR / 'results.json').read_text(encoding='utf-8'))
    if hashlib.sha256(um.DATA_FILE.read_bytes()).hexdigest() != saved['dataset']['sha256']:
        sys.exit('UCI dataset differs from the one used by the model comparison.')
    dev, _ = um.split(um.load_dataset())
    y, folds = dev[um.TARGET].to_numpy(), dev['cv_fold'].to_numpy()
    out = {'source': str(um.RESULTS_DIR / 'results.json'), 'rows': len(dev), 'events': int(y.sum()),
           'prevalence': float(y.mean()), 'patients': int(dev[um.GROUP].nunique()), 'models': {}}
    for algorithm in ('majority', *um.ALGORITHMS):
        params = saved['best'][algorithm]['params']
        per_fold, scores = um.cross_validate(algorithm, params, dev)
        stored = next(e for e in saved['cv'][algorithm] if e['params'] == params)['per_fold']
        difference = max(abs(a['roc_auc'] - b['roc_auc']) for a, b in zip(per_fold, stored))
        fold_pr = [float(average_precision_score(y[folds == f], scores[folds == f])) for f in sorted(np.unique(folds))]
        entry = {'params': params, 'max_abs_difference_to_saved_fold_roc_auc': difference,
                 'cv_summary': {**{m: {'mean': float(np.mean([f[m] for f in per_fold])), 'sd': float(np.std([f[m] for f in per_fold]))}
                                   for m in um.METRICS},
                                'pr_auc': {'mean': float(np.mean(fold_pr)), 'sd': float(np.std(fold_pr))}},
                 'pooled': {'roc_auc': float(roc_auc_score(y, scores)), 'pr_auc': float(average_precision_score(y, scores)),
                            'calibration_raw': uv.calibration_metrics(y, scores)}}
        if algorithm != 'majority':
            entry['pooled']['calibration_platt'] = uv.calibration_metrics(y, uv.cross_fitted('sigmoid', scores, y, folds))
        out['models'][algorithm] = entry
        print(f'UCI {algorithm}: ROC-AUC {entry["cv_summary"]["roc_auc"]["mean"]:.4f} (saved difference {difference:.2e}), '
              f'PR-AUC {entry["cv_summary"]["pr_auc"]["mean"]:.4f}', flush=True)
    out['seconds'] = round(time.perf_counter() - started, 1)
    write_json(out_root / 'uci_reference.json', out)
    return out


# --------------------------------------------------------------------------- comparison

def compare(stage, out_root=RESULTS_DIR):
    dataset = json.loads((out_root / stage / 'dataset.json').read_text(encoding='utf-8'))
    uci = json.loads((out_root / 'uci_reference.json').read_text(encoding='utf-8'))
    models_path = out_root / stage / 'models.json'
    synthea = json.loads(models_path.read_text(encoding='utf-8')) if models_path.exists() else None
    volume = dataset['volume_and_labels']
    lines = ['| | UCI Diabetes 130-US (development set) | Synthea extended (' + stage + ') |', '|---|---|---|',
             f"| Rows / patients | {uci['rows']:,} / {uci['patients']:,} | {volume['index_rows']:,} / {volume['index_patients']:,} |",
             f"| Events / prevalence | {uci['events']:,} / {uci['prevalence']:.2%} | "
             f"{volume['unplanned']['events']} / {volume['unplanned']['rate']:.2%} |", '']
    header = '| Data | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | PR-AUC / prevalence | Brier (Platt) | Calibration slope (Platt) | ECE (Platt) |'
    lines += [header, '|' + '---|' * 2 + '---:|' * 10]
    for algorithm in ('majority', *um.ALGORITHMS):
        m = uci['models'][algorithm]
        s, cal = m['cv_summary'], m['pooled'].get('calibration_platt', m['pooled']['calibration_raw'])
        lines.append(f"| UCI | {LABELS[algorithm]} | " + ' | '.join(f"{s[k]['mean']:.3f}" for k in (*um.METRICS, 'pr_auc'))
                     + f" | {s['pr_auc']['mean'] / uci['prevalence']:.2f} | {cal['brier']:.4f} | {cal['calibration_slope']:.2f} | {cal['ece']:.4f} |")
    if synthea:
        prevalence = synthea['events'] / synthea['rows']
        for name in model_names():
            s = synthea['cv'][name]['summary']
            pooled = synthea['pooled'][name]['summary']
            cal = pooled.get('calibration_platt', pooled['calibration_raw'])
            label = LABELS.get(name.split(':')[0], name) + (f" ({name.split(':')[1]})" if ':' in name else '')
            lines.append(f'| Synthea | {label} | ' + ' | '.join(f"{s[k]['mean']:.3f}" for k in METRICS)
                         + f" | {s['pr_auc']['mean'] / prevalence:.2f} | {cal['brier']:.4f} | {cal['calibration_slope']:.2f} | {cal['ece']:.4f} |")
    text = '\n'.join(lines) + '\n'
    (out_root / stage / 'comparison.md').write_text(text, encoding='utf-8')
    print(text)


# --------------------------------------------------------------------------- figures

PALETTE = {'logistic_regression': '#2a78d6', 'random_forest': '#eb6834', 'xgboost': '#1baf7a',
           'index_lookup': '#52514e', 'reference': '#a8a7a2'}
STYLE = {'logistic_regression': '-', 'random_forest': '--', 'xgboost': '-.', 'index_lookup': (0, (1, 1.5))}


def _pyplot():
    import matplotlib  # noqa: PLC0415
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt  # noqa: PLC0415
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.25,
                         'font.size': 9, 'axes.titlesize': 10})
    return plt


def save(figure, path_stem):
    for suffix in ('png', 'pdf'):
        figure.savefig(f'{path_stem}.{suffix}', dpi=200, bbox_inches='tight')


def figure_events(df, result, out_dir):
    """(a) unplanned events per 1,000 patients in each independent seed batch, (b) readmission delay by mechanism."""
    plt = _pyplot()
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={'width_ratios': [1, 1.3]})
    batches = result['seed_replication']['batches']
    seeds = [b['seed'] for b in batches]
    per_1000 = [b['events_per_1000_patients'] for b in batches]
    errors = [[p - 1000 * b['ci95'][0] * b['rows'] / b['patients_exported'] for p, b in zip(per_1000, batches)],
              [1000 * b['ci95'][1] * b['rows'] / b['patients_exported'] - p for p, b in zip(per_1000, batches)]]
    left.errorbar(range(len(seeds)), per_1000, yerr=errors, fmt='o', color=PALETTE['logistic_regression'], markersize=5,
                  capsize=0, linewidth=1.2)
    pooled = 1000 * result['volume_and_labels']['unplanned']['events'] / result['volume_and_labels']['patients_exported']
    left.axhline(pooled, color=PALETTE['index_lookup'], linewidth=1, linestyle='--')
    left.annotate(f'pooled {pooled:.1f}', (len(seeds) - 0.5, pooled), textcoords='offset points', xytext=(0, 4),
                  ha='right', fontsize=8, color=PALETTE['index_lookup'])
    left.set(xticks=range(len(seeds)), xticklabels=[str(s) for s in seeds], xlabel='Batch seed (1,000 living patients each)',
             ylabel='Unplanned 30-day readmissions\nper 1,000 exported patients', title='(a) Events per independent batch (95% CI)')
    names = [m for m in (*MECHANISMS, 'unclassified') if (df['mechanism'] == m).any()]
    rng = np.random.default_rng(SAMPLE_SEED)
    for i, name in enumerate(names):
        gaps = df.loc[df['mechanism'] == name, 'outcome_days_to_next_unplanned_admission'].to_numpy(dtype=float)
        right.scatter(gaps, i + rng.uniform(-0.18, 0.18, len(gaps)), s=14, color=PALETTE['logistic_regression'],
                      alpha=0.75, edgecolors='white', linewidths=0.5)
    right.set(yticks=range(len(names)), yticklabels=[f'{MECHANISM_LABELS[n]} (n={(df["mechanism"] == n).sum()})' for n in names],
              xlim=(0, 30.5), xlabel='Days from index discharge to unplanned readmission',
              title='(b) Readmission delay by generating mechanism')
    right.grid(axis='y', alpha=0)
    figure.tight_layout()
    save(figure, out_dir / 'events_by_batch_and_mechanism')
    plt.close(figure)


def figure_models(df, oof, result, out_dir):
    """ROC and precision-recall curves (first repeat, pooled out-of-fold) of the full models and the lookup."""
    plt = _pyplot()
    y = df[TARGET].to_numpy()
    seed = REPEAT_SEEDS[0]
    figure, (roc_axis, pr_axis) = plt.subplots(1, 2, figsize=(10, 4.2))
    for name in ['index_lookup', *[f'{a}:full' for a in ALGORITHMS]]:
        key = name.split(':')[0]
        scores = oof[(name, seed)]
        fpr, tpr, _ = roc_curve(y, scores)
        precision, recall, _ = precision_recall_curve(y, scores)
        summary = result['pooled'][name]['summary']
        roc_axis.plot(fpr, tpr, color=PALETTE[key], linestyle=STYLE[key], linewidth=1.6,
                      label=f'{LABELS[key]} (AUC {summary["roc_auc"]["mean"]:.3f})')
        pr_axis.plot(recall, precision, color=PALETTE[key], linestyle=STYLE[key], linewidth=1.6,
                     label=f'{LABELS[key]} (AP {summary["pr_auc"]["mean"]:.3f})')
    roc_axis.plot([0, 1], [0, 1], color=PALETTE['reference'], linestyle=':', linewidth=1, label='Chance (AUC 0.500)')
    pr_axis.axhline(y.mean(), color=PALETTE['reference'], linestyle=':', linewidth=1, label=f'Prevalence ({y.mean():.3f})')
    roc_axis.set(xlabel='False positive rate', ylabel='True positive rate', xlim=(0, 1), ylim=(0, 1),
                 title='(a) ROC, pooled out-of-fold (repeat 1)')
    pr_axis.set(xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1), title='(b) Precision-recall, pooled out-of-fold')
    roc_axis.legend(loc='lower right', fontsize=8, frameon=False)
    pr_axis.legend(loc='upper right', fontsize=8, frameon=False)
    figure.suptitle('Synthea unplanned 30-day readmission: full feature set vs. index-admission lookup '
                    '(AUC/AP = mean of 5 repeats)', fontsize=9)
    figure.tight_layout()
    save(figure, out_dir / 'roc_pr_curves')
    plt.close(figure)


# --------------------------------------------------------------------------- tracing (post hoc)

def trace_unclassified(stage, raw_dir, out_root=RESULTS_DIR):
    """Post hoc, after describe: for every unplanned event that the pre-specified rules leave 'unclassified', the
    index and readmission encounters with the procedures and conditions recorded in the readmission encounter,
    so that the generating module can be identified from the raw bundle."""
    out = []
    for seed in STAGES[stage]:
        run = run_name(seed)
        analysis = pd.read_csv(PROCESSED_DIR / run / 'readmission_analysis.csv', keep_default_na=False, dtype=str)
        events = analysis[(analysis['index_eligible'] == '1') & (analysis['readmitted_30d_unplanned'] == '1')]
        events = events[[mechanism(t, r) == 'unclassified' for t, r in
                         zip(events['next_unplanned_admission_type'], events['next_unplanned_admission_reason'])]]
        bundles = bundle_index(Path(raw_dir) / run / 'fhir')
        for _, event in events.iterrows():
            bundle = json.loads(bundles[event['patient_id']].read_bytes())
            resources = [e['resource'] for e in bundle['entry']]
            target = f"urn:uuid:{event['next_unplanned_encounter_id']}"
            encounter = next(r for r in resources if r['resourceType'] == 'Encounter'
                             and r['id'] == event['next_unplanned_encounter_id'])

            def in_readmission(resource):
                return (resource.get('encounter') or {}).get('reference') == target

            def display(resource):
                return ((resource.get('code') or {}).get('coding') or [{}])[0].get('display')
            out.append({
                'seed': seed, 'patient': event['patient_id'][:8],
                'index': f"{event['admission_type']} | {event['admission_reason'] or 'no reason'} | LOS {event['length_of_stay_days']} d",
                'days_to_readmission': float(event['days_to_next_unplanned_admission']),
                'readmission': f"{event['next_unplanned_admission_type']} | {event['next_unplanned_admission_reason'] or 'no reason'}",
                'readmission_hours': round((datetime.fromisoformat(encounter['period']['end']) -
                                            datetime.fromisoformat(encounter['period']['start'])).total_seconds() / 3600, 2),
                'readmission_procedures': sorted({display(r) for r in resources if r['resourceType'] == 'Procedure' and in_readmission(r)}),
                'readmission_conditions': sorted({display(r) for r in resources if r['resourceType'] == 'Condition' and in_readmission(r)}),
            })
    write_json(out_root / stage / 'unclassified_trace.json', out)
    for row in out:
        print(json.dumps(row, ensure_ascii=False))
    return out


# --------------------------------------------------------------------------- generation settings check

def settings_check(check_fhir, reference_fhir, out_root=RESULTS_DIR):
    """Do the low-memory generation settings change simulated content? The patients of a small check run with
    the same seed and end date occupy the first population slots of the reference run, so every resource of
    each check patient is compared with the same-id resource of the reference run (Provenance excluded: it only
    lists the bundle's other resources)."""
    def resources(path):
        bundle = json.loads(Path(path).read_bytes())
        return {(e['resource']['resourceType'], e['resource']['id']): e['resource'] for e in bundle.get('entry', [])
                if e.get('resource', {}).get('resourceType') not in (None, 'Provenance')}
    check, ref = bundle_index(check_fhir), bundle_index(reference_fhir)
    totals, differing = Counter(), Counter()
    examples = []
    for patient_id, path in sorted(check.items()):
        if patient_id not in ref:
            totals['patients_missing_in_reference'] += 1
            continue
        totals['patients_compared'] += 1
        a, b = resources(path), resources(ref[patient_id])
        totals['resources_only_in_check'] += len(a.keys() - b.keys())
        totals['resources_only_in_reference'] += len(b.keys() - a.keys())
        for key in a.keys() & b.keys():
            totals['resources_compared'] += 1
            if a[key] != b[key]:
                differing[key[0]] += 1
                if len(examples) < 5:
                    fields = sorted(k for k in a[key].keys() | b[key].keys() if a[key].get(k) != b[key].get(k))
                    examples.append({'resource': f'{key[0]}/{key[1]}', 'fields': fields})
    result = {'check_fhir': str(check_fhir), 'reference_fhir': str(reference_fhir), **totals,
              'resources_differing': sum(differing.values()), 'differing_by_type': dict(differing), 'examples': examples}
    write_json(out_root / 'settings_check.json', result)
    print(json.dumps(result, indent=2))
    return result


# --------------------------------------------------------------------------- protocol, io

def protocol():
    """Everything fixed before the analysis, with the hash of this file."""
    return {'created_utc': now(), 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'stages': STAGES, 'run_name': RUN_NAME, 'target': TARGET, 'secondary_label': ALL_CAUSE,
            'features': list(FEATURES), 'index_groups': INDEX_GROUPS, 'mechanisms': MECHANISMS,
            'fixed_mechanism_classes': FIXED_CLASSES, 'criteria': CRITERIA, 'riley_assumptions': RILEY,
            'stage2_rule': STAGE2_RULE, 'univariate_auc_flag': UNIVARIATE_AUC_FLAG,
            'truncation_sample_per_batch': TRUNCATION_SAMPLE_PER_BATCH,
            'models': {'repeat_seeds': REPEAT_SEEDS, 'folds': FOLDS, 'threshold': THRESHOLD, 'params': MODEL_PARAMS,
                       'rare_level_min_count': RARE_LEVEL_MIN_COUNT, 'feature_sets': FEATURE_SETS,
                       'lookup_key': LOOKUP_KEY, 'bootstrap_replicates': BOOTSTRAP_REPLICATES,
                       'within_group_min_class': WITHIN_GROUP_MIN_CLASS},
            'decision_rule': {'tier_a_fails': 'no model training', 'tier_a_passes_tier_b_fails': 'diagnostic experiment only',
                              'both_pass': 'readmission risk model evaluation'}}


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _json(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (tuple, set)):
        return list(value)
    raise TypeError(type(value))


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('protocol')
    p = sub.add_parser('describe')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--raw-dir', type=Path, default=DEFAULT_RAW_DIR)
    p.add_argument('--truncation-sample', type=int, default=TRUNCATION_SAMPLE_PER_BATCH)
    p = sub.add_parser('models')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--raw-dir', type=Path, default=DEFAULT_RAW_DIR)
    sub.add_parser('uci')
    p = sub.add_parser('trace')
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--raw-dir', type=Path, default=DEFAULT_RAW_DIR)
    p = sub.add_parser('settings-check')
    p.add_argument('check_fhir', type=Path)
    p.add_argument('reference_fhir', type=Path)
    p = sub.add_parser('compare')
    p.add_argument('--stage', choices=STAGES, required=True)
    args = parser.parse_args()
    if args.command == 'protocol':
        path = RESULTS_DIR / 'protocol.json'
        if path.exists():
            sys.exit(f'{path} exists: the protocol is written once, before the analysis.')
        write_json(path, protocol())
        print(f'wrote {path}')
    elif args.command == 'describe':
        describe(args.stage, args.raw_dir, args.truncation_sample)
    elif args.command == 'models':
        models(args.stage, args.raw_dir)
    elif args.command == 'uci':
        uci_reference()
    elif args.command == 'trace':
        trace_unclassified(args.stage, args.raw_dir)
    elif args.command == 'settings-check':
        settings_check(args.check_fhir, args.reference_fhir)
    elif args.command == 'compare':
        compare(args.stage)
    return 0


if __name__ == '__main__':
    sys.exit(main())
