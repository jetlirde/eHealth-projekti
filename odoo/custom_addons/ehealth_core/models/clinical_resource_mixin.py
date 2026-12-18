from odoo import _, api, fields, models
from odoo.exceptions import ValidationError


class EhealthClinicalResourceMixin(models.AbstractModel):
    """A FHIR resource about one patient, recorded in one of that patient's encounters.

    Shared by Observation, Condition and MedicationRequest. In Synthea all three always carry a
    subject and an encounter reference (docs/synthea_fhir_analysis.md §3). FHIR makes the encounter
    optional, so the field is too.

    The encounter is where a resource was recorded, not when it happened. Synthea dates some resources
    after their encounter ended (survey scores, diagnoses, renewed prescriptions), and some Conditions
    point to an encounter months before their onset. Anything time-dependent must use the resource's
    own timestamp.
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
        """'label · YYYY-MM-DD', with the date in the user's timezone."""
        self.ensure_one()
        local = moment and fields.Datetime.context_timestamp(self, moment)
        return ' · '.join(filter(None, [label or self.fhir_id, local and local.strftime('%Y-%m-%d')]))
