import base64
from pathlib import Path

from odoo import _, api, fields, models
from odoo.exceptions import UserError
from odoo.fields import Command

from ..services.fhir_batch_import import MAX_BUNDLES, MIB, FhirBatchImport

IMPORT_DIR_PARAM = 'ehealth_core.fhir_import_dir'
# Without the parameter: the repository's data/synthea/fhir/, the git-ignored folder for FHIR bundles
# selected for import (README). This file is <project>/odoo/custom_addons/ehealth_core/wizard/.
DEFAULT_IMPORT_DIR = Path(__file__).resolve().parents[4] / 'data' / 'synthea' / 'fhir'


class EhealthFhirImportWizard(models.TransientModel):
    """Import one uploaded FHIR R4 bundle, or a sample folder of bundles, and show what happened.

    The import itself is FhirBatchImport (services/fhir_batch_import.py). Folders are read from the
    FHIR import directory only: the system parameter ehealth_core.fhir_import_dir (settable by
    administrators only), else DEFAULT_IMPORT_DIR. A folder name cannot leave that directory.
    """
    _name = 'ehealth.fhir.import.wizard'
    _description = 'Import FHIR Bundles'

    source = fields.Selection(
        [('file', 'One bundle file'), ('folder', 'Sample folder')], required=True, default='file')
    bundle_file = fields.Binary(string='Bundle File', attachment=False, help='A FHIR R4 Bundle as JSON.')
    bundle_filename = fields.Char()
    folder = fields.Char(
        help=f'Subfolder of the FHIR import directory. All its *.json files are imported in name order, '
             f'at most {MAX_BUNDLES} per run.')
    import_dir = fields.Char(string='FHIR Import Directory', compute='_compute_import_dir')
    state = fields.Selection([('draft', 'New'), ('done', 'Imported')], required=True, default='draft')
    summary = fields.Text(readonly=True)
    failed_count = fields.Integer(string='Failed Bundles', readonly=True)
    line_ids = fields.One2many('ehealth.fhir.import.wizard.line', 'wizard_id', string='Bundles', readonly=True)

    def _compute_import_dir(self):
        for wizard in self:
            wizard.import_dir = str(self._import_root())

    @api.model
    def _import_root(self):
        return Path(self.env['ir.config_parameter'].sudo().get_param(IMPORT_DIR_PARAM) or DEFAULT_IMPORT_DIR).resolve()

    def _folder_path(self):
        root = self._import_root()
        folder = (root / (self.folder or '').strip()).resolve()
        if not self.folder or folder == root or not folder.is_relative_to(root):
            raise UserError(_('Choose a subfolder of the FHIR import directory %s.', root))
        return folder

    def action_import(self):
        self.ensure_one()
        batch = FhirBatchImport(self.env)
        if self.source == 'file':
            if not self.bundle_file:
                raise UserError(_('Choose a FHIR bundle file.'))
            report = batch.import_data(self.bundle_filename or 'bundle.json', base64.b64decode(self.bundle_file))
        else:
            report = batch.import_files(batch.folder_files(self._folder_path()))
        self.write({
            'state': 'done',
            'summary': '\n'.join(report.summary_lines()),
            'failed_count': report.failed,
            'bundle_file': False,
            'line_ids': [Command.create({
                'sequence': number,
                'filename': result.filename,
                'state': 'imported' if result.ok else 'failed',
                'size_mib': result.size / MIB,
                'entries': result.entries,
                'patient': result.ok and result.outcomes('Patient'),
                'encounter': result.ok and result.outcomes('Encounter'),
                'condition': result.ok and result.outcomes('Condition'),
                'observation': result.ok and result.outcomes('Observation'),
                'medication_request': result.ok and result.outcomes('MedicationRequest'),
                'skipped': result.skipped,
                'seconds': result.seconds,
                'sha256': result.sha256,
                'error': result.error or False,
            }) for number, result in enumerate(report.bundles, 1)],
        })
        return {
            'type': 'ir.actions.act_window',
            'name': _('FHIR Import Result'),
            'res_model': self._name,
            'res_id': self.id,
            'view_mode': 'form',
            'target': 'new',
        }


class EhealthFhirImportWizardLine(models.TransientModel):
    """The outcome of one bundle of an import run."""
    _name = 'ehealth.fhir.import.wizard.line'
    _description = 'FHIR Bundle Import Result'
    _order = 'sequence, id'

    wizard_id = fields.Many2one('ehealth.fhir.import.wizard', required=True, ondelete='cascade')
    sequence = fields.Integer()
    filename = fields.Char(string='File')
    state = fields.Selection([('imported', 'Imported'), ('failed', 'Failed, rolled back')], string='Status')
    size_mib = fields.Float(string='Size (MiB)', digits=(16, 2))
    entries = fields.Integer(help='Bundle entries of all resource types.')
    patient = fields.Char(string='Patient', help='Created / updated / unchanged.')
    encounter = fields.Char(string='Encounter', help='Created / updated / unchanged.')
    condition = fields.Char(string='Condition', help='Created / updated / unchanged.')
    observation = fields.Char(string='Observation', help='Created / updated / unchanged.')
    medication_request = fields.Char(string='MedicationRequest', help='Created / updated / unchanged.')
    skipped = fields.Integer(help='Entries of resource types that are not imported (Procedure, Immunization, ...).')
    seconds = fields.Float(string='Duration (s)', digits=(16, 2))
    sha256 = fields.Char(string='SHA-256')
    error = fields.Text()

