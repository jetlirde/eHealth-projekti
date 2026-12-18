"""Charlson comorbidity categories for the Condition codes that occur in the Synthea data.

Categories and weights: Charlson et al. (1987), J Chronic Dis 40:373-383, the comorbidity component of
the LACE readmission index. ICD-10 ranges follow Quan et al. (2005), Med Care 43:1130-1139. Synthea
codes most conditions in SNOMED CT, so every SNOMED code below was assigned by hand from its display.
The list covers only codes that occur in the pilot run (synthea-4.0.0_p1000_seed42_..., 464 distinct
condition codes) and clearly belong to a category. Unlisted codes are not guessed.

Deliberately not mapped: Prediabetes, Hyperglycemia and Metabolic syndrome (not diabetes); carcinoma in
situ, "Neoplasm of prostate" without a malignancy statement and non-melanoma skin cancer (ICD-10 C44,
excluded by Quan); Chronic kidney disease stages 1-2 (Charlson counts moderate or severe renal disease
only); Cerebral palsy without a hemiplegia/diplegia statement; acute fractures with spinal cord injury;
"Awaiting transplantation of kidney" (a situation; the renal diagnosis itself is coded separately).
Peripheral vascular disease, peptic ulcer disease and moderate/severe liver disease have no codes in
the data, so they never occur.

This is a documented approximation for synthetic data, not a validated Charlson implementation.
"""

# category: (weight, label)
CATEGORIES = {
    'myocardial_infarction': (1, 'Myocardial infarction'),
    'congestive_heart_failure': (1, 'Congestive heart failure'),
    'peripheral_vascular_disease': (1, 'Peripheral vascular disease'),
    'cerebrovascular_disease': (1, 'Cerebrovascular disease'),
    'dementia': (1, 'Dementia'),
    'chronic_pulmonary_disease': (1, 'Chronic pulmonary disease'),
    'rheumatic_disease': (1, 'Rheumatic disease'),
    'peptic_ulcer_disease': (1, 'Peptic ulcer disease'),
    'mild_liver_disease': (1, 'Mild liver disease'),
    'diabetes_uncomplicated': (1, 'Diabetes without chronic complication'),
    'diabetes_complicated': (2, 'Diabetes with chronic complication'),
    'hemiplegia_paraplegia': (2, 'Hemiplegia or paraplegia'),
    'renal_disease': (2, 'Moderate or severe renal disease'),
    'malignancy': (2, 'Any malignancy, including leukemia and lymphoma'),
    'severe_liver_disease': (3, 'Moderate or severe liver disease'),
    'metastatic_solid_tumor': (6, 'Metastatic solid tumor'),
    'hiv_aids': (6, 'AIDS/HIV'),
}

# A category that is present makes the other one irrelevant (Charlson scoring rules).
SUPERSEDES = {
    'diabetes_complicated': 'diabetes_uncomplicated',
    'metastatic_solid_tumor': 'malignancy',
    'severe_liver_disease': 'mild_liver_disease',
}

SNOMED_CODES = {
    'myocardial_infarction': {
        '22298006': 'Myocardial infarction (disorder)',
        '401303003': 'Acute ST segment elevation myocardial infarction (disorder)',
        '401314000': 'Acute non-ST segment elevation myocardial infarction (disorder)',
        '399211009': 'History of myocardial infarction (situation)',
    },
    'congestive_heart_failure': {
        '88805009': 'Chronic congestive heart failure (disorder)',
        '84114007': 'Heart failure (disorder)',
    },
    'cerebrovascular_disease': {
        '230690007': 'Cerebrovascular accident (disorder)',
    },
    'dementia': {
        '26929004': "Alzheimer's disease (disorder)",
        '230265002': "Familial Alzheimer's disease of early onset (disorder)",
    },
    'chronic_pulmonary_disease': {
        '185086009': 'Chronic obstructive bronchitis (disorder)',
        '87433001': 'Pulmonary emphysema (disorder)',
        '233678006': 'Childhood asthma (disorder)',
    },
    'rheumatic_disease': {
        '69896004': 'Rheumatoid arthritis (disorder)',
    },
    'mild_liver_disease': {
        '128302006': 'Chronic hepatitis C (disorder)',
    },
    'diabetes_uncomplicated': {
        '44054006': 'Diabetes mellitus type 2 (disorder)',
    },
    'diabetes_complicated': {
        '127013003': 'Disorder of kidney due to diabetes mellitus (disorder)',
        '90781000119102': 'Microalbuminuria due to type 2 diabetes mellitus (disorder)',
        '157141000119108': 'Proteinuria due to type 2 diabetes mellitus (disorder)',
        '368581000119106': 'Neuropathy due to type 2 diabetes mellitus (disorder)',
        '1551000119108': 'Nonproliferative diabetic retinopathy due to type II diabetes mellitus',
        '1501000119109': 'Proliferative diabetic retinopathy due to type II diabetes mellitus',
        '97331000119101': 'Macular edema and retinopathy due to type 2 diabetes mellitus (disorder)',
    },
    'hemiplegia_paraplegia': {
        '698754002': 'Chronic paralysis due to lesion of spinal cord (disorder)',
    },
    'renal_disease': {
        '433144002': 'Chronic kidney disease stage 3 (disorder)',
        '431857002': 'Chronic kidney disease stage 4 (disorder)',
        '46177005': 'End-stage renal disease (disorder)',
        '161665007': 'History of renal transplant (situation)',
    },
    'malignancy': {
        '254837009': 'Malignant neoplasm of breast (disorder)',
        '363406005': 'Malignant neoplasm of colon (disorder)',
        '109838007': 'Overlapping malignant neoplasm of colon (disorder)',
        '93761005': 'Primary malignant neoplasm of colon (disorder)',
        '254637007': 'Non-small cell lung cancer (disorder)',
        '424132000': 'Non-small cell carcinoma of lung, TNM stage 1 (disorder)',
        '93143009': 'Leukemia, disease (disorder)',
        '109989006': 'Multiple myeloma (disorder)',
    },
    'metastatic_solid_tumor': {
        '94260004': 'Metastatic malignant neoplasm to colon (disorder)',
        '94503003': 'Metastatic malignant neoplasm to prostate (disorder)',
    },
    'hiv_aids': {
        '86406008': 'Human immunodeficiency virus infection (disorder)',
    },
}

# Quan et al. (2005) ICD-10 three-character ranges for the malignancy categories. Synthea's dental and
# oral-cancer module codes these conditions in ICD-10-CM.
_ICD10_MALIGNANCY = [('C00', 'C26'), ('C30', 'C34'), ('C37', 'C41'), ('C43', 'C43'), ('C45', 'C58'),
                     ('C60', 'C76'), ('C81', 'C85'), ('C88', 'C88'), ('C90', 'C97')]
_ICD10_METASTATIC = [('C77', 'C80')]

SNOMED_SYSTEM = 'http://snomed.info/sct'
ICD10_SYSTEMS = ('http://hl7.org/fhir/sid/icd-10-cm', 'http://hl7.org/fhir/sid/icd-10')

_BY_SNOMED = {code: category for category, codes in SNOMED_CODES.items() for code in codes}


def _in_ranges(code, ranges):
    head = code[:3]
    return any(low <= head <= high for low, high in ranges)


def category(code_system, code):
    """The Charlson category of one coded condition, or None."""
    if code_system == SNOMED_SYSTEM:
        return _BY_SNOMED.get(code)
    if code_system in ICD10_SYSTEMS and code:
        if _in_ranges(code, _ICD10_METASTATIC):
            return 'metastatic_solid_tumor'
        if _in_ranges(code, _ICD10_MALIGNANCY):
            return 'malignancy'
    return None


def categories(conditions):
    """The Charlson categories of (code_system, code) pairs, after the superseding rules."""
    found = {category(system, code) for system, code in conditions} - {None}
    return found - {SUPERSEDES[c] for c in found if c in SUPERSEDES}


def index(found):
    """Charlson comorbidity index (1987 weights) of a set of categories from categories()."""
    return sum(CATEGORIES[c][0] for c in found)
