from odoo import fields, models


class EhealthObservationComponent(models.Model):
    """One Observation.component, e.g. the systolic value of a blood pressure panel.

    Components have no FHIR id: they are part of their observation, are deleted with it, and are
    replaced as a whole when a re-import changes them.
    """
    _name = 'ehealth.observation.component'
    _description = 'Observation Component'
    _inherit = ['ehealth.observation.value.mixin']
    _order = 'observation_id, sequence, id'
    _rec_name = 'code_display'

    observation_id = fields.Many2one(
        'ehealth.observation', string='Observation', required=True, index=True, ondelete='cascade')
    sequence = fields.Integer(help='Position in Observation.component (0 = first).')
    code_system = fields.Char(
        required=True, help='System of the component.code coding used: the first LOINC coding, else the first coding.')
    code = fields.Char(required=True, help='component.code (LOINC in Synthea).')
    code_display = fields.Char(string='Component', help='Display of the component.code coding.')
