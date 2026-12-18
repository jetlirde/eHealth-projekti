"""Copy a reproducible random sample of Synthea patient bundles for the controlled Odoo FHIR import.

The sample is drawn with random.Random(seed).sample() from the sorted file names of the patient
bundles of one Synthea run. hospitalInformation*/practitionerInformation* bundles hold no patient
and are left out. The bundles are copied unchanged into data/synthea/fhir/<name>/ (git-ignored), the
FHIR import directory of the wizard eHealth → Import FHIR. A manifest with the source run, the seed
and the size and SHA-256 of every file is written next to that folder (<name>.manifest.json), so the
folder holds nothing but bundles. The raw run is only read, and an existing sample is never
overwritten.

Usage (from the repository root):
    .venv\\Scripts\\python.exe scripts\\make_fhir_sample.py                       # 15 bundles, seed 42, latest run
    .venv\\Scripts\\python.exe scripts\\make_fhir_sample.py --size 10 --seed 7 --fhir-dir <raw>\\<run>\\fhir

Raw runs are looked up as in analyze_synthea_fhir.py: --raw-dir, else the environment variable
EHEALTH_SYNTHEA_RAW_DIR, else data/synthea/raw/.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR_ENV = 'EHEALTH_SYNTHEA_RAW_DIR'
DEFAULT_RAW_DIR = PROJECT_ROOT / 'data' / 'synthea' / 'raw'
DEFAULT_OUT_DIR = PROJECT_ROOT / 'data' / 'synthea' / 'fhir'
NON_PATIENT_PREFIXES = ('hospitalInformation', 'practitionerInformation')
# Same limit as the import workflow (services/fhir_batch_import.py MAX_BUNDLES).
MAX_SIZE = 50


def default_fhir_dir(raw_dir):
    runs = sorted((p for p in raw_dir.glob('*/fhir') if p.is_dir()), key=lambda p: p.stat().st_mtime)
    if not runs:
        sys.exit(f'No Synthea run found under {raw_dir} - pass --fhir-dir or --raw-dir.')
    return runs[-1]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--fhir-dir', type=Path, help='Synthea fhir/ folder (default: latest run in --raw-dir)')
    parser.add_argument('--raw-dir', type=Path, default=Path(os.environ.get(RAW_DIR_ENV) or DEFAULT_RAW_DIR),
                        help=f'folder with Synthea runs (default: ${RAW_DIR_ENV}, else data/synthea/raw)')
    parser.add_argument('--size', type=int, default=15, help=f'number of patient bundles (1-{MAX_SIZE}, default 15)')
    parser.add_argument('--seed', type=int, default=42, help='random seed (default 42)')
    parser.add_argument('--name', help='sample name (default: <population>_seed<seed>_n<size>, e.g. p1000_seed42_n15)')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR, help='FHIR import directory (default: data/synthea/fhir)')
    args = parser.parse_args()
    if not 1 <= args.size <= MAX_SIZE:
        sys.exit(f'--size must be between 1 and {MAX_SIZE}: this is a controlled sample.')

    fhir_dir = (args.fhir_dir or default_fhir_dir(args.raw_dir)).resolve()
    run = fhir_dir.parent.name
    population = re.search(r'_(p\d+)_', run)
    name = args.name or f'{population.group(1) if population else run}_seed{args.seed}_n{args.size}'
    target = args.out_dir.resolve() / name
    manifest_path = target.with_name(f'{name}.manifest.json')
    if target.exists() or manifest_path.exists():
        sys.exit(f'{target} already exists. Samples are never overwritten: choose another --name.')

    patients = sorted(p.name for p in fhir_dir.glob('*.json') if not p.name.startswith(NON_PATIENT_PREFIXES))
    if len(patients) < args.size:
        sys.exit(f'{fhir_dir} has only {len(patients)} patient bundles.')
    chosen = sorted(random.Random(args.seed).sample(patients, args.size))

    target.mkdir(parents=True)
    files = []
    for filename in chosen:
        data = (fhir_dir / filename).read_bytes()
        (target / filename).write_bytes(data)
        if sha256((target / filename).read_bytes()) != sha256(data):
            sys.exit(f'Copy of {filename} differs from the source.')
        files.append({'filename': filename, 'size_bytes': len(data), 'sha256': sha256(data)})

    manifest = {
        'name': name,
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'source_run': run,
        'source_fhir_dir': str(fhir_dir),
        'patient_bundles_in_run': len(patients),
        'selection': f'random.Random({args.seed}).sample(sorted patient bundle names, {args.size}), sorted',
        'seed': args.seed,
        'size': args.size,
        'total_bytes': sum(f['size_bytes'] for f in files),
        'files': files,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'{args.size} of {len(patients)} patient bundles of {run}')
    print(f'-> {target} ({manifest["total_bytes"] / 2**20:.1f} MiB)')
    print(f'manifest: {manifest_path}')


if __name__ == '__main__':
    main()
