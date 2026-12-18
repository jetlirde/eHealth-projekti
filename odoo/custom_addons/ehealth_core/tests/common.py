"""Test fixtures: three small Synthea FHIR R4 transaction bundles in tests/data/.

Every resource in them is copied unchanged from the development run
synthea-4.0.0_p100_seed42_ref20261122; only the bundles were reduced to the entries below.

synthea_bundle_patient_a.json  Patient A (living) + AMB, IMP, EMER encounters + 1 Observation
synthea_bundle_patient_b.json  Patient B (deceased 1994) + HH, EMER, AMB (death certification)
synthea_bundle_patient_c.json  Patient C (living) + 5 AMB encounters with 3 Conditions, 7 Observations,
                               3 MedicationRequests, 1 Medication and 1 MedicationAdministration
"""
import json
from pathlib import Path

from odoo.tests import TransactionCase

DATA_DIR = Path(__file__).parent / 'data'

# Dependants first: ondelete='restrict' refuses to delete a record that others still reference.
EHEALTH_MODELS = ('ehealth.medication.request', 'ehealth.observation', 'ehealth.condition',
                  'ehealth.encounter', 'ehealth.patient')

def _fixture_id(letter, index):
    path = DATA_DIR / f'synthea_bundle_patient_{letter}.json'
    return json.loads(path.read_bytes())['entry'][index]['resource']['id']


PATIENT_A = _fixture_id('a', 0)
PATIENT_A_AMB = _fixture_id('a', 1)    # 1995-02-11T00:59:04+01:00, crosses midnight in UTC
PATIENT_A_IMP = _fixture_id('a', 2)    # Hospital admission, exactly 24 h, no reasonCode
PATIENT_A_EMER = _fixture_id('a', 3)
PATIENT_A_OBSERVATION = _fixture_id('a', 4)  # body temperature, two LOINC codings

PATIENT_B = _fixture_id('b', 0)
PATIENT_B_HH = _fixture_id('b', 1)     # hospice, 1990-11-10 -> 1990-11-20
PATIENT_B_EMER = _fixture_id('b', 2)
PATIENT_B_DEATH_CERT = _fixture_id('b', 3)

# Patient C: Gamma FamilyC, born 2007-06-17.
PATIENT_C = _fixture_id('c', 0)
PATIENT_C_ENC_2009 = _fixture_id('c', 1)       # asthma diagnosed
PATIENT_C_ENC_MEDROXY = _fixture_id('c', 3)    # 2022-06-11, injection given
PATIENT_C_ENC_SEPT = _fixture_id('c', 7)       # 2022-09-18, encounter of the cystitis Condition
PATIENT_C_ENC_UTI = _fixture_id('c', 9)        # 2022-11-16, urine tests + ciprofloxacin
PATIENT_C_ENC_2026 = _fixture_id('c', 14)       # 2026-08-16 05:37-06:25 +02:00, general exam
PATIENT_C_ASTHMA = _fixture_id('c', 2)         # resolved 2026-06-22
PATIENT_C_CYSTITIS = _fixture_id('c', 8)       # onset 2022-11-16, abated 2022-11-18
PATIENT_C_TBI = _fixture_id('c', 15)            # active, no abatement
PATIENT_C_URINE_CULTURE = _fixture_id('c', 12)  # valueString
PATIENT_C_LEUKOCYTES = _fixture_id('c', 11)     # valueQuantity 12.521 /[HPF]
PATIENT_C_NITRITE = _fixture_id('c', 10)        # valueCodeableConcept
PATIENT_C_BLOOD_PRESSURE = _fixture_id('c', 17)  # components 88 / 118 mm[Hg]
PATIENT_C_SMOKING = _fixture_id('c', 18)        # valueCodeableConcept, social-history
PATIENT_C_WEIGHT = _fixture_id('c', 16)         # valueQuantity 78.9 kg
PATIENT_C_GAD7 = _fixture_id('c', 19)           # effective 06:44, after the encounter end
PATIENT_C_MEDROXY = _fixture_id('c', 5)        # medicationReference -> Medication
PATIENT_C_MEDROXY_MEDICATION = _fixture_id('c', 4)
PATIENT_C_CIPRO = _fixture_id('c', 13)          # inline, reason = cystitis
PATIENT_C_FLUTICASONE = _fixture_id('c', 20)    # inline, active, reason = asthma

BUNDLES = ('a', 'b', 'c')


class EhealthImportCase(TransactionCase):
    """A TransactionCase that starts without eHealth records.

    The database the tests run on (ehealth_thesis) holds committed eHealth data, e.g. the fixture
    bundles or a controlled Synthea sample. Importer tests expect to create the fixture records and
    count them, so the class first deletes all eHealth records. The deletion happens inside the test
    transaction and is rolled back with it: committed data is never changed.
    """

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        for model in EHEALTH_MODELS:
            cls.env[model].search([]).unlink()


def load_bundle(name):
    """A fresh copy of a fixture bundle ('a', 'b' or 'c'), safe to modify."""
    return json.loads((DATA_DIR / f'synthea_bundle_patient_{name}.json').read_text(encoding='utf-8'))


def fixture_resource(resource_id):
    """A fresh copy of one fixture resource, looked up by id in all bundles."""
    for name in BUNDLES:
        for entry in load_bundle(name)['entry']:
            if entry['resource']['id'] == resource_id:
                return entry['resource']
    raise KeyError(resource_id)
