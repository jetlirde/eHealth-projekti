"""Recreate the three reduced test bundles locally from the 100-living pilot, never from a database."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'odoo/custom_addons/ehealth_core/tests/data'
PILOT = ROOT / 'data/synthea/raw/synthea-4.0.0_p100_seed42_ref20261122/fhir'
# Zero-based positions in sorted patient files and source transaction entries.
SELECTION = {'a': (1, [0, 1, 25, 333, 339]), 'b': (2, [0, 570, 969, 980]),
             'c': (57, [0, 27, 28, 276, 278, 279, 282, 311, 312, 318, 325, 328, 334, 343,
                        696, 697, 702, 705, 708, 710, 717])}


def main():
    paths = sorted(p for p in PILOT.glob('*.json')
                   if not p.name.startswith(('hospitalInformation', 'practitionerInformation')))
    if len(paths) != 113:
        raise ValueError('Expected the 113 pilot bundles')
    for name, (i, indices) in SELECTION.items():
        entries = json.loads(paths[i].read_bytes())['entry']
        subset = [entries[j] for j in indices]
        if subset[0]['resource']['resourceType'] != 'Patient':
            raise ValueError('Unexpected pilot order')
        if name in ('a', 'b'):
            official = next(n for n in subset[0]['resource']['name'] if n.get('use') == 'official')
            official.update(given=['Test', 'Alpha' if name == 'a' else 'Beta'], family='Family'+name.upper())
        obj = dict(resourceType='Bundle', type='transaction', entry=subset)
        out = FIXTURES / f'synthea_bundle_patient_{name}.json'
        if out.exists():
            if json.loads(out.read_bytes()) != obj:
                raise ValueError('Different fixture already exists')
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open('x', encoding='utf-8') as f:
                json.dump(obj, f, ensure_ascii=False, indent=2)
    print('Three local test bundles verified.')


if __name__ == '__main__':
    main()
