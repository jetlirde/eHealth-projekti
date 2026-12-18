from odoo import api, fields, models

from ..services.fhir_mapping import OBSERVATION_CATEGORY, OBSERVATION_STATUS, OBSERVATION_VALUE_TYPE


class EhealthObservationValueMixin(models.AbstractModel):
    """The value[x] of an Observation or of one of its components, in the forms Synthea exports.

    value_type records which FHIR element was present. It is the only way to tell a missing quantity
    from a measured 0, because Odoo stores an empty Float as 0.0.
    """
    _name = 'ehealth.observation.value.mixin'
    _description = 'Observation Value Mixin'

    value_type = fields.Selection(
        list(OBSERVATION_VALUE_TYPE.items()),
        help='The value[x] element present in FHIR: valueQuantity, valueCodeableConcept or valueString. '
             'Empty when there is no value, e.g. on a blood pressure panel, whose values are its components.')
    value_quantity = fields.Float(
        string='Quantity',
        help='valueQuantity.value. Only meaningful when the value type is Quantity (Odoo stores an empty number as 0).')
    value_unit = fields.Char(string='Unit', help='valueQuantity.unit (UCUM in Synthea).')
    value_code_system = fields.Char(string='Value Code System', help='System of the valueCodeableConcept coding.')
    value_code = fields.Char(help='Code of the valueCodeableConcept coding.')
    value_display = fields.Char(string='Coded Value', help='Display of the valueCodeableConcept coding.')
    value_string = fields.Char(string='Text Value', help='valueString.')
    value_summary = fields.Char(string='Value', compute='_compute_value_summary')

    @api.depends('value_type', 'value_quantity', 'value_unit', 'value_display', 'value_code', 'value_string')
    def _compute_value_summary(self):
        for record in self:
            if record.value_type == 'quantity':
                record.value_summary = ' '.join(filter(None, ['%.10g' % record.value_quantity, record.value_unit]))
            elif record.value_type == 'codeable_concept':
                record.value_summary = record.value_display or record.value_code
            elif record.value_type == 'string':
                record.value_summary = record.value_string
            else:
                record.value_summary = False


class EhealthObservation(models.Model):
    """One FHIR R4 Observation: a lab result, vital sign, survey score or social-history finding.

    Panels such as blood pressure have no value of their own. Their values are components (systolic
    and diastolic blood pressure exist in Synthea only as components of LOINC 85354-9). Not stored:
    the US Core profile metadata and the narrative.
    """
    _name = 'ehealth.observation'
    _description = 'Observation'
    _inherit = ['ehealth.clinical.resource.mixin', 'ehealth.observation.value.mixin']
    _order = 'effective_datetime desc, id desc'
    _rec_names_search = ['code_display', 'code', 'fhir_id']

    status = fields.Selection(
        list(OBSERVATION_STATUS.items()), required=True,
        help='Observation.status (FHIR ObservationStatus). Synthea always exports "final".')
    category = fields.Selection(
        list(OBSERVATION_CATEGORY.items()),
        help='First observation-category code of Observation.category.')
    code_system = fields.Char(
        required=True, help='System of the Observation.code coding used: the first LOINC coding, else the first coding.')
    code = fields.Char(required=True, help='Observation.code: LOINC for nearly all Synthea observations.')
    code_display = fields.Char(string='Observation', help='Display of the Observation.code coding.')
    effective_datetime = fields.Datetime(
        string='Effective', required=True,
        help='Observation.effectiveDateTime: the clinically relevant time of the observation.')
    issued_datetime = fields.Datetime(
        string='Issued', help='Observation.issued: release of this result version. Missing excludes it from scoring.')
    component_ids = fields.One2many('ehealth.observation.component', 'observation_id', string='Components')

    @api.depends('component_ids.code_display', 'component_ids.value_summary')
    def _compute_value_summary(self):
        super()._compute_value_summary()
        for observation in self:
            if not observation.value_summary and observation.component_ids:
                observation.value_summary = '; '.join(
                    f'{component.code_display or component.code}: {component.value_summary}'
                    for component in observation.component_ids if component.value_summary) or False

    @api.depends('code_display', 'code', 'effective_datetime')
    @api.depends_context('tz')
    def _compute_display_name(self):
        for observation in self:
            observation.display_name = observation._dated_display_name(
                observation.code_display or observation.code, observation.effective_datetime)
