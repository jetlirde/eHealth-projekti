from odoo import fields, models
from odoo.exceptions import AccessError, UserError

from ..services.ml_client import request_score
from ..services.readmission_risk import ReadmissionFeatureBuilder, feature_hash, validate_features

MANAGER_GROUP = 'ehealth_core.group_ehealth_manager'


class EhealthEncounterReadmission(models.Model):
    """30-day readmission model score of an inpatient encounter (thesis prototype, research/demo only).

    The score comes from the XGBoost model trained on UCI Diabetes 130-US (docs/ml_model_comparison.md),
    served locally by ml/service/readmission_service.py. It is calculated on demand by an eHealth
    Manager, at the encounter's discharge, and stored with enough metadata to identify the model and
    the exact input (feature hash). It is an uncalibrated ranking score, not a probability.
    """
    _inherit = 'ehealth.encounter'

    readmission_risk_score = fields.Float(
        string='Model Risk Score', digits=(16, 4), readonly=True, copy=False,
        help='Output of the readmission model for this discharge. A score for ranking, not a calibrated '
             'probability of readmission.')
    readmission_score_basis = fields.Selection(
        [('uci_population', 'Meets the UCI study inclusion criteria'),
         ('demonstration_only', 'Outside the UCI study population: demonstration only')],
        string='Population Check', readonly=True, copy=False)
    readmission_score_note = fields.Text(
        string='Population Notes', readonly=True, copy=False,
        help='UCI inclusion criteria that this encounter does not meet.')
    readmission_model_version = fields.Char(string='Model', readonly=True, copy=False)
    readmission_model_artifact = fields.Char(
        string='Model Artifact SHA-256', readonly=True, copy=False,
        help='Checksum of the model file that produced the score.')
    readmission_scored_at = fields.Datetime(string='Calculated', readonly=True, copy=False)
    readmission_feature_cutoff = fields.Datetime(
        string='Data Cutoff', readonly=True, copy=False,
        help='UTC discharge second. The original fraction is stored separately.')
    readmission_cutoff_ns = fields.Integer(
        string='Cutoff nanoseconds', readonly=True, copy=False,
        help='Nanoseconds within the discharge second at calculation time.')
    readmission_feature_hash = fields.Char(
        string='Input Hash', readonly=True, copy=False,
        help='SHA-256 of the 26 input values, to verify the input without storing a copy of it.')

    def _check_readmission_prediction_eligibility(self):
        """{'scorable': bool, 'eligible': bool, 'reasons': [str]} (UCI inclusion criteria, docs §5)."""
        self.ensure_one()
        return ReadmissionFeatureBuilder(self.env).eligibility(self)

    def _readmission_features(self):
        """The 26 model inputs at the discharge of this encounter, validated against the model contract."""
        self.ensure_one()
        features = ReadmissionFeatureBuilder(self.env).features(self)
        problems = validate_features(features)
        if problems:
            raise UserError(self.env._('The computed inputs do not match the model contract:\n%s', '\n'.join(problems)))
        return features

    def action_calculate_readmission_risk(self):
        self.ensure_one()
        if not self.env.user.has_group(MANAGER_GROUP):
            raise AccessError(self.env._('Only eHealth Managers can calculate readmission risk scores.'))
        check = self._check_readmission_prediction_eligibility()
        if not check['scorable']:
            raise UserError(self.env._('This encounter cannot be scored:\n- %s', '\n- '.join(check['reasons'])))
        features = self._readmission_features()
        result = request_score(self.env, features)
        self.write({
            'readmission_risk_score': result['risk_score'],
            'readmission_score_basis': 'uci_population' if check['eligible'] else 'demonstration_only',
            'readmission_score_note': '\n'.join(check['reasons']) or False,
            'readmission_model_version': result['model_version'],
            'readmission_model_artifact': result['model_artifact_sha256'],
            'readmission_scored_at': fields.Datetime.now(),
            'readmission_feature_cutoff': self.period_end,
            'readmission_cutoff_ns': (self.time_fractions or {}).get('period_end', 0),
            'readmission_feature_hash': feature_hash(features),
        })
        return True
