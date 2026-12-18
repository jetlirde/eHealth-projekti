"""Run the controlled FHIR import of ehealth_core from the command line and print its report.

The same workflow as the wizard eHealth → Import FHIR (services/fhir_batch_import.py): every bundle
is imported in its own savepoint, re-imports are idempotent, the user must be an eHealth Manager, and
at most 50 bundles are accepted per run. Each path is a bundle file or a folder, whose *.json files are
imported in name order. Files are only read. The imported bundles are committed at the end, unless
--dry-run is given.

Usage (from the repository root, with config\\odoo.conf in place):
    .venv\\Scripts\\python.exe scripts\\import_fhir_bundles.py data\\synthea\\fhir\\p1000_seed42_n15
    .venv\\Scripts\\python.exe scripts\\import_fhir_bundles.py <folder> --report data\\processed\\fhir_import\\run1.json
    .venv\\Scripts\\python.exe scripts\\import_fhir_bundles.py <bundle.json> --dry-run

Odoo is loaded from ..\\odoo19ce, as in run_odoo.ps1. The running Odoo server does not need to be
stopped. The exit status is 1 if a bundle failed.
"""
import argparse
import json
import sys
import threading
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ODOO_ROOT = PROJECT_ROOT.parent / 'odoo19ce'
CONFIG = PROJECT_ROOT / 'config' / 'odoo.conf'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('paths', nargs='+', type=Path, help='bundle files or folders of bundle files')
    parser.add_argument('-d', '--database', default='ehealth_thesis', help='database (default: ehealth_thesis)')
    parser.add_argument('--login', default='admin', help='Odoo user to import as, an eHealth Manager (default: admin)')
    parser.add_argument('--report', type=Path, help='also write the report as JSON to this file')
    parser.add_argument('--dry-run', action='store_true', help='import and report, then roll back')
    args = parser.parse_args()
    if not CONFIG.exists():
        sys.exit(f'Missing {CONFIG} - copy config\\odoo.conf.example to config\\odoo.conf and adjust it.')

    sys.path.insert(0, str(ODOO_ROOT))
    import odoo  # noqa: F401, PLC0415 - the Odoo checkout is only on sys.path from here on
    from odoo import api  # noqa: PLC0415
    from odoo.exceptions import UserError  # noqa: PLC0415
    from odoo.modules.registry import Registry  # noqa: PLC0415
    from odoo.tools import config  # noqa: PLC0415

    config.parse_config(['-c', str(CONFIG), '-d', args.database, '--no-http', '--log-level=warn'], setup_logging=True)
    from odoo.addons.ehealth_core.services.fhir_batch_import import FhirBatchImport  # noqa: PLC0415

    threading.current_thread().dbname = args.database
    with Registry(args.database).cursor() as cr:
        env = api.Environment(cr, api.SUPERUSER_ID, {})
        user = env['res.users'].search([('login', '=', args.login)])
        if not user:
            sys.exit(f'No user with login {args.login!r} in {args.database}.')
        try:
            batch = FhirBatchImport(env(user=user.id))
            files = [file for path in args.paths for file in (batch.folder_files(path) if path.is_dir() else [path])]
            report = batch.import_files(files)
        except UserError as exc:    # includes AccessError: not an eHealth Manager
            cr.rollback()
            sys.exit(f'Import refused: {exc}')
        if args.dry_run:
            cr.rollback()
        else:
            cr.commit()

    print('\n'.join(report.text_lines()))
    print('Rolled back (--dry-run).' if args.dry_run else f'Committed to {args.database} as {args.login}.')
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        result = {'database': args.database, 'login': args.login, 'dry_run': args.dry_run,
                  'paths': [str(path) for path in args.paths], **report.as_dict()}
        args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'Report: {args.report}')
    return 1 if report.failed else 0


if __name__ == '__main__':
    sys.exit(main())
