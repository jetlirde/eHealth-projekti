{
    'name': 'eHealth Core',
    'version': '19.0.1.5.0',
    'summary': 'Core module of the FHIR-based eHealth thesis platform',
    'description': """
eHealth Core
============
Foundation module of the eHealth Master's thesis platform: an FHIR-based
eHealth system with Machine Learning prediction of 30-day hospital
readmission risk.

Current scope:

* Patient, Encounter, Condition, Observation (with components) and
  MedicationRequest models holding the subset of FHIR R4 that Synthea exports
  and the thesis uses, keyed by the FHIR resource id;
* an idempotent FHIR R4 JSON importer for these resources, including the
  Medication resources that medication requests reference (Synthea
  transaction bundles);
* a controlled import workflow for eHealth Managers (eHealth > Import FHIR):
  one uploaded bundle or a small sample folder of bundles, each bundle in its
  own savepoint, with a per-bundle report and timing;
* read access for internal users, write and import access for eHealth Managers;
* a 30-day readmission model score on inpatient encounters (research/demo
  prototype): the 26 model inputs are computed at the discharge and sent to
  a local ML service (ml/service), which returns an uncalibrated risk score.
""",
    'author': 'eHealth thesis project',
    'category': 'Healthcare',
    'license': 'LGPL-3',
    'depends': ['base'],
    'data': [
        'security/ehealth_security.xml',
        'security/ir.model.access.csv',
        'views/ehealth_patient_views.xml',
        'views/ehealth_encounter_views.xml',
        'views/ehealth_encounter_readmission_views.xml',
        'views/ehealth_observation_views.xml',
        'views/ehealth_condition_views.xml',
        'views/ehealth_medication_request_views.xml',
        'wizard/fhir_import_wizard_views.xml',
        'views/ehealth_menus.xml',
    ],
    'installable': True,
    'application': True,
}
