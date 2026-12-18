"""Read-only access to the UCI "Diabetes 130-US Hospitals for Years 1999-2008" dataset, and its raw audit.

Source: UCI Machine Learning Repository, dataset 296, https://doi.org/10.24432/C5230J (CC BY 4.0),
downloaded unchanged by scripts/download_uci_diabetes.py into data/uci_diabetes/raw/. Variable
semantics follow the UCI variable table and Strack et al. (2014), https://doi.org/10.1155/2014/781670.

Nothing here modifies or filters the data: load_raw returns every row as the original strings, and
audit() only counts. Cleaning and cohort decisions are in uci_preprocessing.py.

Raw conventions (verified in the file, not assumed):
* "?" marks a missing value (race, weight, payer_code, medical_specialty, diag_1..3);
* "None" in max_glu_serum and A1Cresult means "test not performed" (UCI: "none if not measured"), a
  valid category and not a missing value;
* the three *_id columns use codes whose IDS_mapping.csv description is NULL, Not Available, Not
  Mapped or Unknown/Invalid for "no information".

Usage (from the repository root):
    .venv\\Scripts\\python.exe ml\\src\\uci_readmission_data.py audit
"""
import argparse
import csv
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / 'data' / 'uci_diabetes' / 'raw'
DATA_FILE = RAW_DIR / 'diabetic_data.csv'
MAPPING_FILE = RAW_DIR / 'IDS_mapping.csv'
MANIFEST_FILE = RAW_DIR / 'MANIFEST.json'
OUT_DIR = PROJECT_ROOT / 'data' / 'processed' / 'ml' / 'uci_diabetes'

ENCOUNTER_ID = 'encounter_id'
PATIENT_ID = 'patient_nbr'
TARGET_SOURCE = 'readmitted'
MISSING = '?'
NOT_MEASURED = 'None'
ID_CODE_COLUMNS = ('admission_type_id', 'discharge_disposition_id', 'admission_source_id')
NUMERIC_COLUMNS = ('time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications',
                   'number_outpatient', 'number_emergency', 'number_inpatient', 'number_diagnoses')
DIAGNOSIS_COLUMNS = ('diag_1', 'diag_2', 'diag_3')
MEDICATION_COLUMNS = (
    'metformin', 'repaglinide', 'nateglinide', 'chlorpropamide', 'glimepiride', 'acetohexamide', 'glipizide',
    'glyburide', 'tolbutamide', 'pioglitazone', 'rosiglitazone', 'acarbose', 'miglitol', 'troglitazone',
    'tolazamide', 'examide', 'citoglipton', 'insulin', 'glyburide-metformin', 'glipizide-metformin',
    'glimepiride-pioglitazone', 'metformin-rosiglitazone', 'metformin-pioglitazone')
# The 50 columns of diabetic_data.csv, in file order (UCI variable table).
COLUMNS = (
    ENCOUNTER_ID, PATIENT_ID, 'race', 'gender', 'age', 'weight', *ID_CODE_COLUMNS[:3], 'time_in_hospital',
    'payer_code', 'medical_specialty', 'num_lab_procedures', 'num_procedures', 'num_medications',
    'number_outpatient', 'number_emergency', 'number_inpatient', *DIAGNOSIS_COLUMNS, 'number_diagnoses',
    'max_glu_serum', 'A1Cresult', *MEDICATION_COLUMNS, 'change', 'diabetesMed', TARGET_SOURCE)
NO_INFORMATION = ('NULL', 'Not Available', 'Not Mapped', 'Unknown/Invalid')
EXPIRED_DISPOSITIONS = ('11', '19', '20', '21')     # Expired (and "Expired ... hospice", Medicaid only)
HOSPICE_DISPOSITIONS = ('13', '14')                 # Hospice / home, Hospice / medical facility
TARGET_VALUES = ('<30', '>30', 'NO')


def load_raw(path=DATA_FILE):
    """All rows of diabetic_data.csv as dicts of the original strings. Checks the header only."""
    with open(path, newline='', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames) != COLUMNS:
            raise ValueError(f'{path}: unexpected header {reader.fieldnames}')
        return list(reader)


def load_id_mappings(path=MAPPING_FILE):
    """{column: {code: description}} from IDS_mapping.csv, which holds three tables separated by ','-only lines."""
    mappings, current = {}, None
    with open(path, newline='', encoding='utf-8') as fh:
        for row in csv.reader(fh):
            if not row or not any(cell.strip() for cell in row):
                current = None
            elif current is None:
                current = row[0].strip()
                mappings[current] = {}
            else:
                mappings[current][row[0].strip()] = row[1].strip()
    if set(mappings) != set(ID_CODE_COLUMNS):
        raise ValueError(f'{path}: unexpected tables {sorted(mappings)}')
    return mappings


def no_information_codes(mappings):
    """{column: set of codes whose description means "no information"}."""
    return {column: {code for code, text in codes.items() if text in NO_INFORMATION}
            for column, codes in mappings.items()}


def verify_manifest(manifest_path=MANIFEST_FILE):
    """True if every file listed in the download manifest still has its recorded size and SHA-256."""
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    for entry in manifest['files']:
        path = Path(manifest_path).parent / entry['filename']
        if not path.exists() or path.stat().st_size != entry['bytes'] \
                or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            return False
    return True


def _share(count, total):
    return round(count / total, 5) if total else None


def audit(rows, mappings):
    """Raw, read-only statistics of the dataset (Phase 3 of docs/uci_readmission_dataset.md)."""
    n = len(rows)
    empty_codes = no_information_codes(mappings)
    encounters = Counter(row[ENCOUNTER_ID] for row in rows)
    per_patient = Counter(row[PATIENT_ID] for row in rows)
    target = Counter(row[TARGET_SOURCE] for row in rows)
    without_ids = Counter(tuple(row[c] for c in COLUMNS if c not in (ENCOUNTER_ID, PATIENT_ID)) for row in rows)

    columns = {}
    for column in COLUMNS:
        values = Counter(row[column] for row in rows)
        top_value, top_count = values.most_common(1)[0]
        info = {'distinct': len(values), 'missing_?': values.get(MISSING, 0),
                'most_frequent': top_value, 'most_frequent_share': _share(top_count, n)}
        if column in ID_CODE_COLUMNS:
            info['no_information_code_rows'] = sum(values[code] for code in empty_codes[column])
            info['values'] = {f'{code} {mappings[column].get(code, "<not in IDS_mapping.csv>")}': count
                              for code, count in sorted(values.items(), key=lambda item: int(item[0]))}
        if column in ('max_glu_serum', 'A1Cresult', 'race', 'gender', 'age', 'change', 'diabetesMed', TARGET_SOURCE,
                      *MEDICATION_COLUMNS):
            info['values'] = dict(values.most_common())
        if column in NUMERIC_COLUMNS:
            numbers = sorted(int(row[column]) for row in rows)
            info.update(min=numbers[0], median=statistics.median(numbers), max=numbers[-1],
                        mean=round(statistics.fmean(numbers), 3))
        columns[column] = info

    # Readmission label of the patient's previous encounter (by encounter_id) vs. this encounter's
    # count of inpatient visits in the year before: evidence on whether encounter_id is chronological.
    by_patient = defaultdict(list)
    for row in rows:
        by_patient[row[PATIENT_ID]].append(row)
    after_early_readmission = [int(later['number_inpatient']) for encounters_of in by_patient.values()
                               for earlier, later in zip(sorted(encounters_of, key=lambda r: int(r[ENCOUNTER_ID])),
                                                         sorted(encounters_of, key=lambda r: int(r[ENCOUNTER_ID]))[1:])
                               if earlier[TARGET_SOURCE] == '<30']
    expired_then_more = sum(
        1 for encounters_of in by_patient.values()
        for i, row in enumerate(sorted(encounters_of, key=lambda r: int(r[ENCOUNTER_ID])))
        if row['discharge_disposition_id'] in EXPIRED_DISPOSITIONS and i < len(encounters_of) - 1)

    suspicious = {
        'gender_unknown_invalid': sum(1 for row in rows if row['gender'] == 'Unknown/Invalid'),
        'time_in_hospital_outside_1_14': sum(1 for row in rows if not 1 <= int(row['time_in_hospital']) <= 14),
        'negative_counts': sum(1 for row in rows for c in NUMERIC_COLUMNS if int(row[c]) < 0),
        'diag_1_missing': columns['diag_1']['missing_?'],
        'all_three_diagnoses_missing': sum(1 for row in rows if all(row[c] == MISSING for c in DIAGNOSIS_COLUMNS)),
        'number_diagnoses_above_9': sum(1 for row in rows if int(row['number_diagnoses']) > 9),
        'expired_or_hospice_discharges': sum(1 for row in rows if row['discharge_disposition_id'] in
                                             EXPIRED_DISPOSITIONS + HOSPICE_DISPOSITIONS),
        'expired_discharges': sum(1 for row in rows if row['discharge_disposition_id'] in EXPIRED_DISPOSITIONS),
        'expired_discharges_labelled_readmitted': sum(1 for row in rows if row['discharge_disposition_id'] in
                                                      EXPIRED_DISPOSITIONS and row[TARGET_SOURCE] != 'NO'),
        'expired_patients_with_a_later_encounter_id': expired_then_more,
        'id_codes_not_in_mapping': {c: sorted({row[c] for row in rows} - set(mappings[c])) for c in ID_CODE_COLUMNS},
        'diagnosis_codes_not_icd9_like': sum(1 for row in rows for c in DIAGNOSIS_COLUMNS
                                             if row[c] != MISSING and not _icd9_like(row[c])),
        'encounters_after_a_lt30_readmission_with_number_inpatient_0': sum(1 for v in after_early_readmission if v == 0),
        'encounters_after_a_lt30_readmission': len(after_early_readmission),
    }
    rows_per_patient = Counter(per_patient.values())
    positives_by_patient = Counter(row[PATIENT_ID] for row in rows if row[TARGET_SOURCE] == '<30')
    return {
        'rows': n,
        'columns': len(COLUMNS),
        'unique_encounters': len(encounters),
        'duplicate_encounter_ids': sum(count - 1 for count in encounters.values() if count > 1),
        'unique_patients': len(per_patient),
        'patients_with_more_than_one_row': sum(1 for count in per_patient.values() if count > 1),
        'rows_of_repeated_patients': sum(count for count in per_patient.values() if count > 1),
        'rows_per_patient': {'max': max(per_patient.values()), 'median': statistics.median(per_patient.values()),
                             'mean': round(n / len(per_patient), 3),
                             'distribution': {str(k): rows_per_patient[k] for k in sorted(rows_per_patient)}},
        'identical_rows_apart_from_ids': sum(count - 1 for count in without_ids.values() if count > 1),
        'target_values': {value: {'rows': target[value], 'share': _share(target[value], n)} for value in TARGET_VALUES},
        'unexpected_target_values': sorted(set(target) - set(TARGET_VALUES)),
        'patients_with_a_lt30_row': len(positives_by_patient),
        'max_lt30_rows_per_patient': max(positives_by_patient.values(), default=0),
        'column_stats': columns,
        'near_constant_columns_99pct': [c for c, info in columns.items() if info['most_frequent_share'] >= 0.99],
        'suspicious': suspicious,
        'identifier_columns': [ENCOUNTER_ID, PATIENT_ID],
    }


def _icd9_like(code):
    """ICD-9-CM style as used in the file: 3 digits with optional decimals, V + 2 digits, or E + 3 digits."""
    head, _, tail = code.partition('.')
    if head[:1] == 'V':
        return len(head) == 3 and head[1:].isdigit() and (not tail or tail.isdigit())
    if head[:1] == 'E':
        return len(head) == 4 and head[1:].isdigit() and (not tail or tail.isdigit())
    return head.isdigit() and 1 <= len(head) <= 3 and (not tail or tail.isdigit())


def audit_lines(result):
    r = result
    lines = [f'rows {r["rows"]:,}, columns {r["columns"]}, unique encounters {r["unique_encounters"]:,} '
             f'(duplicate ids {r["duplicate_encounter_ids"]}), unique patients {r["unique_patients"]:,}',
             f'patients with >1 row {r["patients_with_more_than_one_row"]:,} covering {r["rows_of_repeated_patients"]:,} rows; '
             f'rows per patient max {r["rows_per_patient"]["max"]}, mean {r["rows_per_patient"]["mean"]}',
             f'rows identical apart from the ids: {r["identical_rows_apart_from_ids"]}',
             'readmitted: ' + ', '.join(f'{k} {v["rows"]:,} ({v["share"]:.2%})' for k, v in r['target_values'].items()),
             f'patients with a <30 row {r["patients_with_a_lt30_row"]:,} (max {r["max_lt30_rows_per_patient"]} per patient)',
             'missing "?": ' + ', '.join(f'{c} {i["missing_?"]:,} ({i["missing_?"] / r["rows"]:.1%})'
                                         for c, i in r['column_stats'].items() if i['missing_?']),
             'no-information id codes: ' + ', '.join(f'{c} {r["column_stats"][c]["no_information_code_rows"]:,}'
                                                     for c in ID_CODE_COLUMNS),
             f'near-constant (>= 99% one value): {r["near_constant_columns_99pct"]}',
             'distinct values: ' + ', '.join(f'{c} {i["distinct"]}' for c, i in r['column_stats'].items()
                                             if c not in (ENCOUNTER_ID, PATIENT_ID)),
             'numeric ranges: ' + '; '.join(f'{c} {i["min"]}-{i["max"]} (median {i["median"]})'
                                            for c, i in r['column_stats'].items() if 'min' in i),
             f'suspicious: {json.dumps(r["suspicious"])}']
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('command', choices=['audit'])
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR)
    args = parser.parse_args()
    if not verify_manifest():
        sys.exit('Raw files differ from MANIFEST.json (or are missing): run scripts/download_uci_diabetes.py.')
    result = audit(load_raw(), load_id_mappings())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'raw_audit.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    lines = audit_lines(result)
    (args.out_dir / 'raw_audit.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
