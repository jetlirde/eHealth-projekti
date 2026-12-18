from odoo import _, api, fields, models
from odoo.exceptions import ValidationError

from ..services.fhir_mapping import FHIR_ID_RE


class EhealthFhirResourceMixin(models.AbstractModel):
    """FHIR resource identity shared by every eHealth model that mirrors a FHIR resource.

    fhir_id is the resource's logical id in the source (Synthea: a UUID). It is the key that keeps
    FHIR imports idempotent, so it is unique per model.
    """
    _name = 'ehealth.fhir.resource.mixin'
    _description = 'FHIR Resource Mixin'

    source_updated = fields.Datetime(
        readonly=True, copy=False, help='Latest supplied FHIR meta.lastUpdated, including any referenced Medication.')
    time_fractions = fields.Json(
        readonly=True, copy=False, help='Nonzero source nanoseconds by datetime field, for cutoff comparisons.')

    fhir_id = fields.Char(
        string='FHIR Resource ID', required=True, copy=False,
        help='Logical id (Resource.id) of the FHIR resource this record was imported from.')

    _fhir_id_unique = models.Constraint(
        'UNIQUE (fhir_id)',
        'A record with this FHIR resource ID already exists.',
    )

    @api.constrains('fhir_id')
    def _check_fhir_id(self):
        for record in self:
            if record.fhir_id and not FHIR_ID_RE.fullmatch(record.fhir_id):
                raise ValidationError(_(
                    '"%s" is not a valid FHIR resource ID (1-64 letters, digits, "-" or ".").',
                    record.fhir_id))
