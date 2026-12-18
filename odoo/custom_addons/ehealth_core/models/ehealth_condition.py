from odoo import api, fields, models

from ..services.fhir_mapping import CONDITION_CLINICAL_STATUS, CONDITION_VERIFICATION_STATUS


class EhealthCondition(models.Model):
    """Store FHIR R4 encounter diagnoses, including Synthea's social findings.

    To reconstruct activity at time t, check recording and abatement dates.
    The exported clinical status reflects the end of the simulation.
    """
    _name = 'ehealth.condition'
    _description = 'Condition'
    _inherit = ['ehealth.clinical.resource.mixin']
    _order = 'onset_datetime desc, id desc'
    _rec_names_search = ['code_display', 'code', 'fhir_id']

    clinical_status = fields.Selection(
        list(CONDITION_CLINICAL_STATUS.items()),
        help='Condition.clinicalStatus as exported (Synthea: at the end of the simulation). It is not the '
             'status at an earlier encounter.')
    verification_status = fields.Selection(
        list(CONDITION_VERIFICATION_STATUS.items()),
        help='Condition.verificationStatus. Synthea always exports "confirmed".')
    code_system = fields.Char(
        required=True,
        help='System of the Condition.code coding used: the first SNOMED CT coding, else the first coding '
             '(Synthea: SNOMED CT, ICD-10 for some dental and oral conditions).')
    code = fields.Char(required=True, help='Condition.code.')
    code_display = fields.Char(string='Condition', help='Display of the Condition.code coding.')
    onset_datetime = fields.Datetime(string='Onset', required=True, help='Condition.onsetDateTime.')
    recorded_datetime = fields.Datetime(
        string='Recorded', help='Condition.recordedDate: when the condition was first recorded. Equal to the onset in Synthea.')
    abatement_datetime = fields.Datetime(
        string='Abatement',
        help='Condition.abatementDateTime: when the condition resolved. Empty if it had not resolved at export time.')
    medication_request_ids = fields.One2many(
        'ehealth.medication.request', 'reason_condition_id', string='Medication Requests',
        help='Medication requests whose reasonReference is this condition.')

    _abatement_after_onset = models.Constraint(
        'CHECK (abatement_datetime IS NULL OR abatement_datetime >= onset_datetime)',
        'A condition cannot abate before its onset.',
    )

    @api.depends('code_display', 'code', 'onset_datetime')
    @api.depends_context('tz')
    def _compute_display_name(self):
        for condition in self:
            condition.display_name = condition._dated_display_name(
                condition.code_display or condition.code, condition.onset_datetime)
