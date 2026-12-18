from odoo import _, api, fields, models
from odoo.exceptions import ValidationError


class EhealthClinicalResourceMixin(models.AbstractModel):
    """Link a Condition, Observation or MedicationRequest to its patient and optional encounter.

    Synthea supplies both links, but events can occur after the encounter ends.
    Use each resource's timestamps for cutoff checks (docs/thesis_phase2_odoo_validation.md).
    """
    _name = 'ehealth.clinical.resource.mixin'
    _description = 'Clinical FHIR Resource Mixin'
    _inherit = ['ehealth.fhir.resource.mixin']

    patient_id = fields.Many2one(
        'ehealth.patient', string='Patient', required=True, index=True, ondelete='restrict',
        help='FHIR subject: the patient the resource is about.')
    encounter_id = fields.Many2one(
        'ehealth.encounter', string='Encounter', index=True, ondelete='restrict',
        domain="[('patient_id', '=', patient_id)]",
        help='FHIR encounter the resource was recorded in. A context, not a timestamp.')

    @api.constrains('patient_id', 'encounter_id')
    def _check_encounter_patient(self):
        for record in self:
            if record.encounter_id and record.encounter_id.patient_id != record.patient_id:
                raise ValidationError(_(
                    'The encounter of %s belongs to another patient.', record.display_name))

    def _dated_display_name(self, label, moment):
        """Format the label and date in the user's time zone."""
        self.ensure_one()
        local = moment and fields.Datetime.context_timestamp(self, moment)
        return ' · '.join(filter(None, [label or self.fhir_id, local and local.strftime('%Y-%m-%d')]))
