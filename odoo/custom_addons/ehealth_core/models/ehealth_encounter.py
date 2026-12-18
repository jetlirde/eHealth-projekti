from odoo import api, fields, models

from ..services.fhir_mapping import ENCOUNTER_CLASS, ENCOUNTER_STATUS


class EhealthEncounter(models.Model):
    """One FHIR R4 Encounter resource, stored as exported.

    A real hospital stay can span several Encounters (e.g. ward -> ICU -> ward transfers). Merging
    them into episodes, separating SNF stays (reason 25675004) and the 30-day readmission rules are
    dataset-level logic that stays in scripts/analyze_synthea_fhir.py for now; this model keeps the
    raw facts those rules need: class, type, reason and period.
    """
    _name = 'ehealth.encounter'
    _description = 'Encounter'
    _inherit = ['ehealth.fhir.resource.mixin']
    _order = 'period_start desc, id desc'
    _rec_name = 'fhir_id'
    _rec_names_search = ['fhir_id', 'type_display']

    patient_id = fields.Many2one(
        'ehealth.patient', string='Patient', required=True, index=True, ondelete='restrict',
        help='Encounter.subject.')
    status = fields.Selection(
        list(ENCOUNTER_STATUS.items()), required=True,
        help='Encounter.status (FHIR EncounterStatus). Synthea always exports "finished".')
    encounter_class = fields.Selection(
        list(ENCOUNTER_CLASS.items()), string='Class', required=True,
        help='Encounter.class.code (v3-ActCode). Synthea also exports skilled-nursing-facility '
             'stays as Inpatient (IMP).')
    type_code = fields.Char(string='Type Code', help='SNOMED CT code of Encounter.type.')
    type_display = fields.Char(string='Type', help='SNOMED CT display of Encounter.type.')
    reason_code = fields.Char(string='Reason Code', help='SNOMED CT code of Encounter.reasonCode.')
    reason_display = fields.Char(string='Reason', help='SNOMED CT display of Encounter.reasonCode.')
    period_start = fields.Datetime(
        string='Admission / Start', required=True, help='Encounter.period.start.')
    period_end = fields.Datetime(
        string='Discharge / End', help='Encounter.period.end. Empty while the encounter is open.')
    duration_hours = fields.Float(
        string='Duration (h)', compute='_compute_duration_hours', store=True, digits=(16, 2),
        help='period.end - period.start in hours. Only meaningful when the end is known.')
    observation_ids = fields.One2many('ehealth.observation', 'encounter_id', string='Observations')
    condition_ids = fields.One2many('ehealth.condition', 'encounter_id', string='Conditions')
    medication_request_ids = fields.One2many('ehealth.medication.request', 'encounter_id', string='Medication Requests')

    _period_end_after_start = models.Constraint(
        'CHECK (period_end IS NULL OR period_end >= period_start)',
        'An encounter cannot end before it starts.',
    )

    @api.depends('period_start', 'period_end')
    def _compute_duration_hours(self):
        for encounter in self:
            if encounter.period_start and encounter.period_end:
                encounter.duration_hours = (encounter.period_end - encounter.period_start).total_seconds() / 3600
            else:
                encounter.duration_hours = False

    @api.depends('encounter_class', 'type_display', 'period_start')
    @api.depends_context('tz')
    def _compute_display_name(self):
        for encounter in self:
            start = encounter.period_start and fields.Datetime.context_timestamp(encounter, encounter.period_start)
            parts = [encounter.encounter_class, encounter.type_display or encounter.fhir_id,
                     start and start.strftime('%Y-%m-%d')]
            encounter.display_name = ' · '.join(filter(None, parts))
