"""Controlled import of a small set of FHIR R4 bundle files, with a per-bundle report.

The import workflow (wizard eHealth → Import FHIR, scripts/import_fhir_bundles.py) runs through this
module. It adds what a workflow needs around FhirImporter, which still does all mapping and writing:

* each bundle is imported in its own savepoint, so it is imported completely or not at all. A
  failing bundle is rolled back and reported, and the other bundles are still imported;
* a report per bundle (outcomes per resource type, skipped entries, error) plus totals and timing;
* only eHealth Managers may run it. This is stricter than FhirImporter alone, which lets any internal
  user re-import unchanged data because that only reads;
* at most MAX_BUNDLES bundles per run: this is for controlled samples, not for loading a whole run.

Files are only read, never modified. Nothing is committed here: the caller's transaction (the
wizard's request, the script's cursor) commits the bundles that were imported.
"""
import hashlib
import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from odoo.exceptions import AccessError, UserError

from .fhir_importer import SUPPORTED_TYPES, FhirImporter
from .fhir_mapping import FhirMappingError

_logger = logging.getLogger(__name__)

MANAGER_GROUP = 'ehealth_core.group_ehealth_manager'
# Synthea's 1,000-patient pilot has 1,131 patient bundles. A run above this limit is refused before
# any file is read, so a whole run cannot be loaded by mistake.
MAX_BUNDLES = 50
OUTCOMES = ('created', 'updated', 'unchanged')
MIB = 1024 * 1024


@dataclass
class BundleResult:
    """What happened to one bundle file. stats are FhirImporter.import_bundle outcomes (empty on failure)."""
    filename: str
    size: int = 0
    sha256: str = ''
    entries: int = 0
    stats: Counter = field(default_factory=Counter)
    error: str = ''
    seconds: float = 0.0

    @property
    def ok(self):
        return not self.error

    @property
    def skipped(self):
        """Entries of unsupported resource types."""
        return sum(_skipped(self.stats).values())

    def outcomes(self, resource_type):
        """'created / updated / unchanged' counts of one resource type."""
        return ' / '.join(f'{self.stats[f"{resource_type} {outcome}"]:,}' for outcome in OUTCOMES)

    def as_dict(self):
        return {
            'filename': self.filename,
            'status': 'imported' if self.ok else 'failed',
            'size_bytes': self.size,
            'sha256': self.sha256,
            'entries': self.entries,
            'seconds': round(self.seconds, 3),
            'outcomes': _outcomes(self.stats),
            'medications_resolved': self.stats['Medication resolved'],
            'skipped': _skipped(self.stats),
            'error': self.error,
        }


@dataclass
class BatchReport:
    """The results of one import run, in file order, with totals over the imported bundles."""
    bundles: list = field(default_factory=list)
    seconds: float = 0.0

    @property
    def failed(self):
        return sum(not result.ok for result in self.bundles)

    @property
    def stats(self):
        return sum((result.stats for result in self.bundles if result.ok), Counter())

    @property
    def size(self):
        return sum(result.size for result in self.bundles)

    @property
    def entries(self):
        """Entries of all bundles read, imported or not."""
        return sum(result.entries for result in self.bundles)

    @property
    def resources(self):
        """Supported resources (SUPPORTED_TYPES) of the imported bundles, whatever their outcome."""
        stats = self.stats
        return sum(stats[f'{rtype} {outcome}'] for rtype in SUPPORTED_TYPES for outcome in OUTCOMES)

    def rate(self, count):
        return count / self.seconds if self.seconds else 0.0

    def summary_lines(self):
        stats = self.stats
        skipped = _skipped(stats)
        lines = [
            f'Bundles: {len(self.bundles)} ({len(self.bundles) - self.failed} imported, {self.failed} failed)'
            f' · {self.size / MIB:.1f} MiB · {self.seconds:.1f} s',
            f'Entries read: {self.entries:,} ({self.rate(self.entries):,.0f}/s)'
            f' · supported resources: {self.resources:,} ({self.rate(self.resources):,.0f}/s)'
            f' · bundles/s: {self.rate(len(self.bundles)):.2f}',
            f'{"":18}{"created":>10}{"updated":>10}{"unchanged":>11}',
        ]
        lines += [f'{rtype:18}' + ''.join(f'{stats[f"{rtype} {outcome}"]:>{width},}'
                                          for outcome, width in zip(OUTCOMES, (10, 10, 11)))
                  for rtype in SUPPORTED_TYPES]
        lines.append(f'Medications resolved: {stats["Medication resolved"]:,} · skipped (unsupported types): '
                     f'{sum(skipped.values()):,}' + (f' ({_top(skipped)})' if skipped else ''))
        return lines

    def text_lines(self):
        """The full report: one block per bundle, then the summary."""
        lines = []
        for number, result in enumerate(self.bundles, 1):
            head = (f'[{number}/{len(self.bundles)}] {result.filename} · {result.size / MIB:.1f} MiB'
                    f' · {result.entries:,} entries · {result.seconds:.2f} s · ')
            if result.ok:
                lines.append(head + 'imported')
                lines.append('    ' + ' · '.join(f'{rtype} {result.outcomes(rtype)}' for rtype in SUPPORTED_TYPES)
                             + f' · skipped {result.skipped:,}')
            else:
                lines.append(head + 'FAILED, rolled back')
                lines.append(f'    {result.error}')
        lines.append('Outcomes per resource type: created / updated / unchanged.')
        return lines + self.summary_lines()

    def as_dict(self):
        stats = self.stats
        return {
            'bundles': [result.as_dict() for result in self.bundles],
            'totals': {
                'bundles': len(self.bundles),
                'imported': len(self.bundles) - self.failed,
                'failed': self.failed,
                'size_bytes': self.size,
                'entries': self.entries,
                'resources': self.resources,
                'seconds': round(self.seconds, 3),
                'bundles_per_second': round(self.rate(len(self.bundles)), 3),
                'entries_per_second': round(self.rate(self.entries), 1),
                'resources_per_second': round(self.rate(self.resources), 1),
                'outcomes': _outcomes(stats),
                'medications_resolved': stats['Medication resolved'],
                'skipped': _skipped(stats),
            },
        }


class FhirBatchImport:

    def __init__(self, env):
        if not env.user.has_group(MANAGER_GROUP):
            raise AccessError(env._('Only eHealth Managers can import FHIR bundles.'))
        self.env = env
        self.importer = FhirImporter(env)

    def folder_files(self, folder):
        """The bundle files of a folder: its *.json files (not recursive), sorted by name."""
        folder = Path(folder)
        if not folder.is_dir():
            raise UserError(self.env._('%s is not a folder.', folder))
        files = sorted(path for path in folder.glob('*.json') if path.is_file())
        if not files:
            raise UserError(self.env._('%s contains no .json files.', folder))
        return files

    def import_files(self, paths):
        """Import bundle files in the given order and return a BatchReport. The files are only read."""
        paths = [Path(path) for path in paths]
        if len(paths) > MAX_BUNDLES:
            raise UserError(self.env._(
                '%(count)s bundle files selected, but at most %(max)s can be imported in one run. '
                'This workflow is meant for controlled samples.', count=len(paths), max=MAX_BUNDLES))
        return self._run((path.name, path.read_bytes) for path in paths)

    def import_data(self, filename, data):
        """Import one bundle given as bytes (an uploaded file) and return a BatchReport."""
        return self._run([(filename, lambda: data)])

    def _run(self, sources):
        report = BatchReport()
        start = time.perf_counter()
        for filename, read in sources:
            report.bundles.append(self._import_bundle(filename, read))
        report.seconds = time.perf_counter() - start
        _logger.info('FHIR import: %s', report.summary_lines()[0])
        return report

    def _import_bundle(self, filename, read):
        result = BundleResult(filename)
        start = time.perf_counter()
        try:
            data = read()
            result.size = len(data)
            result.sha256 = hashlib.sha256(data).hexdigest()
            bundle = json.loads(data)
            entries = bundle.get('entry') if isinstance(bundle, dict) else None
            result.entries = len(entries) if isinstance(entries, list) else 0
            with self.env.cr.savepoint():
                result.stats = self.importer.import_bundle(bundle)
        except AccessError:
            raise   # a missing right is not a property of the bundle: abort the whole run
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            result.error = f'Invalid JSON: {exc}'
        except (FhirMappingError, UserError, OSError) as exc:
            result.error = str(exc)
        except Exception as exc:
            # Not an expected data problem (e.g. a database constraint the mapper does not check):
            # still reported per bundle, with the traceback in the server log.
            result.error = f'{type(exc).__name__}: {exc}'
            _logger.exception('Unexpected error while importing FHIR bundle %s', filename)
        result.seconds = time.perf_counter() - start
        if result.error:
            _logger.warning('FHIR bundle %s not imported (rolled back): %s', filename, result.error)
        else:
            _logger.info('FHIR bundle %s imported in %.2f s', filename, result.seconds)
        return result


def _outcomes(stats):
    return {rtype: {outcome: stats[f'{rtype} {outcome}'] for outcome in OUTCOMES} for rtype in SUPPORTED_TYPES}


def _skipped(stats):
    return {key.removesuffix(' skipped'): count for key, count in sorted(stats.items()) if key.endswith(' skipped')}


def _top(counts, k=4):
    ranked = sorted(counts.items(), key=lambda item: -item[1])
    return ', '.join(f'{name} {count:,}' for name, count in ranked[:k]) + (', …' if len(ranked) > k else '')
