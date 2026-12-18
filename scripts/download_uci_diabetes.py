"""Download the official UCI "Diabetes 130-US Hospitals for Years 1999-2008" dataset (id 296).

Downloads the zip archive from the UCI Machine Learning Repository into data/uci_diabetes/raw/
(git-ignored), extracts its members next to it unchanged, and writes MANIFEST.json with the source,
download time, byte sizes and SHA-256 checksums. Nothing is overwritten: if the archive is already
there, the script only verifies every file against the manifest and exits with status 1 on any
difference.

Dataset: Clore J, Cios K, DeShazo J, Strack B. Diabetes 130-US Hospitals for Years 1999-2008.
UCI Machine Learning Repository, 2014. https://doi.org/10.24432/C5230J. License: CC BY 4.0.

Usage (from the repository root):
    .venv\\Scripts\\python.exe scripts\\download_uci_diabetes.py
"""
import hashlib
import json
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / 'data' / 'uci_diabetes' / 'raw'
SOURCE_URL = 'https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip'
ARCHIVE = RAW_DIR / 'diabetes+130-us+hospitals+for+years+1999-2008.zip'
MANIFEST = RAW_DIR / 'MANIFEST.json'
DATASET = {
    'name': 'Diabetes 130-US Hospitals for Years 1999-2008',
    'uci_id': 296,
    'repository_url': 'https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008',
    'doi': '10.24432/C5230J',
    'license': 'CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/legalcode)',
    'citation': 'Strack B, DeShazo JP, Gennings C, Olmo JL, Ventura S, Cios KJ, Clore JN. Impact of HbA1c '
                'Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. '
                'BioMed Research International 2014;2014:781670. https://doi.org/10.1155/2014/781670',
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def describe(path):
    return {'filename': path.name, 'bytes': path.stat().st_size, 'sha256': sha256(path)}


def verify():
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    problems = []
    for entry in manifest['files']:
        path = RAW_DIR / entry['filename']
        if not path.exists():
            problems.append(f'missing: {entry["filename"]}')
        elif describe(path) != entry:
            problems.append(f'changed: {entry["filename"]}')
    for problem in problems:
        print(problem)
    print('all files match MANIFEST.json' if not problems else 'VERIFICATION FAILED')
    return 1 if problems else 0


def main():
    if ARCHIVE.exists() or MANIFEST.exists():
        if not MANIFEST.exists():
            sys.exit(f'{ARCHIVE} exists without MANIFEST.json - move it away and download again.')
        print(f'{ARCHIVE.name} already downloaded - verifying only (nothing is overwritten).')
        return verify()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_at = datetime.now(timezone.utc).isoformat(timespec='seconds')
    print(f'downloading {SOURCE_URL}')
    with urllib.request.urlopen(SOURCE_URL, timeout=120) as response, open(ARCHIVE, 'xb') as fh:
        fh.write(response.read())
    files = [describe(ARCHIVE)]
    with zipfile.ZipFile(ARCHIVE) as archive:
        for member in archive.infolist():
            target = RAW_DIR / Path(member.filename).name
            if member.is_dir():
                continue
            with archive.open(member) as source, open(target, 'xb') as fh:   # 'x': never overwrite
                fh.write(source.read())
            files.append(describe(target))
    MANIFEST.write_text(json.dumps({**DATASET, 'source_url': SOURCE_URL, 'downloaded_utc': downloaded_at,
                                    'files': files}, indent=2) + '\n', encoding='utf-8')
    for entry in files:
        print(f'{entry["filename"]:60} {entry["bytes"]:>10,} bytes  sha256 {entry["sha256"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
