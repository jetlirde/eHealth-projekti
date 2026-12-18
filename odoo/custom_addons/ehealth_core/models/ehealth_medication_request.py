from odoo import _, api, fields, models
from odoo.exceptions import ValidationError

from ..services.fhir_mapping import MEDICATION_REQUEST_CATEGORY, MEDICATION_REQUEST_INTENT, MEDICATION_REQUEST_STATUS


class EhealthMedicationRequest(models.Model):
    """One FHIR R4 MedicationRequest: the ordering of one RxNorm medication for a patient.

    Synthea names the medication in one of two ways: inline (medicationCodeableConcept), or through a
    separate Medication resource (medicationReference, used for medicines that are also administered).
    Both are stored the same way. The Medication resource contributes only its code, and its id is kept
    in medication_fhir_id. MedicationAdministration is not stored, because it repeats the medication,
    encounter and reason of its request.

    Synthea exports no end date. status only tells whether the medication was still active at the end
    of the simulation, so it is not the status at an earlier moment. Not stored: dosageInstruction,
    requester (a conditional reference to a Practitioner outside the patient bundle), the US Core
    profile metadata and the narrative.
    """
    _name = 'ehealth.medication.request'
    _description = 'Medication Request'
    _inherit = ['ehealth.clinical.resource.mixin']
    _order = 'authored_on desc, id desc'
    _rec_names_search = ['medication_display', 'medication_code', 'fhir_id']

    status = fields.Selection(
        list(MEDICATION_REQUEST_STATUS.items()), required=True,
        help='MedicationRequest.status as exported (Synthea: "active" if the medication was not stopped by '
             'the end of the simulation, else "completed"). It is not the status at an earlier encounter.')
    intent = fields.Selection(
        list(MEDICATION_REQUEST_INTENT.items()), required=True,
        help='MedicationRequest.intent. Synthea always exports "order".')
    category = fields.Selection(
        list(MEDICATION_REQUEST_CATEGORY.items()),
        help='First medicationrequest-category code of MedicationRequest.category.')
    medication_code_system = fields.Char(
        string='Medication Code System', required=True,
        help='System of the medication coding used: the first RxNorm coding, else the first coding.')
    medication_code = fields.Char(required=True, help='RxNorm code of medicationCodeableConcept or of the referenced Medication.')
    medication_display = fields.Char(string='Medication', help='Display of the medication coding.')
    medication_fhir_id = fields.Char(
        string='Medication Resource ID',
        help='Id of the Medication resource that medicationReference points to. Empty when the medication is inline.')
    authored_on = fields.Datetime(
        required=True, help='MedicationRequest.authoredOn: when the medication was ordered. Synthea exports no end date.')
    reason_condition_id = fields.Many2one(
        'ehealth.condition', string='Reason', index=True, ondelete='restrict',
        domain="[('patient_id', '=', patient_id)]",
        help='MedicationRequest.reasonReference. Usually a condition diagnosed at an earlier encounter.')
    reason_code = fields.Char(string='Reason Code', help='SNOMED CT code of MedicationRequest.reasonCode.')
    reason_display = fields.Char(string='Reason (coded)', help='SNOMED CT display of MedicationRequest.reasonCode.')

    @api.constrains('patient_id', 'reason_condition_id')
    def _check_reason_patient(self):
        for request in self:
            if request.reason_condition_id and request.reason_condition_id.patient_id != request.patient_id:
                raise ValidationError(_(
                    'The reason condition of %s belongs to another patient.', request.display_name))

    @api.depends('medication_display', 'medication_code', 'authored_on')
    @api.depends_context('tz')
    def _compute_display_name(self):
        for request in self:
            request.display_name = request._dated_display_name(
                request.medication_display or request.medication_code, request.authored_on)
