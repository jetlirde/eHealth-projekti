from odoo import api, fields, models

from ..services.fhir_mapping import ADMINISTRATIVE_GENDER


class EhealthPatient(models.Model):
    """Store patient demographics separately from res.partner business contacts.

    Only the FHIR resource ID identifies the patient. Contact details, extensions
    and narrative are omitted.
    """
    _name = 'ehealth.patient'
    _description = 'Patient'
    _inherit = ['ehealth.fhir.resource.mixin']
    _order = 'family_name, given_name, id'
    _rec_names_search = ['name', 'fhir_id']

    name = fields.Char(compute='_compute_name', store=True)
    given_name = fields.Char(
        string='Given Names',
        help='Patient.name.given of the official name, separated by spaces.')
    family_name = fields.Char(help='Patient.name.family of the official name.')
    gender = fields.Selection(
        list(ADMINISTRATIVE_GENDER.items()),
        help='Patient.gender (FHIR AdministrativeGender).')
    birth_date = fields.Date(help='Patient.birthDate.')
    deceased_datetime = fields.Datetime(
        string='Deceased',
        help='Patient.deceasedDateTime. Empty when the source does not record a death.')
    encounter_ids = fields.One2many('ehealth.encounter', 'patient_id', string='Encounters')
    observation_ids = fields.One2many('ehealth.observation', 'patient_id', string='Observations')
    condition_ids = fields.One2many('ehealth.condition', 'patient_id', string='Conditions')
    medication_request_ids = fields.One2many('ehealth.medication.request', 'patient_id', string='Medication Requests')

    @api.depends('given_name', 'family_name', 'fhir_id')
    def _compute_name(self):
        for patient in self:
            patient.name = ' '.join(filter(None, [patient.given_name, patient.family_name])) or patient.fhir_id
