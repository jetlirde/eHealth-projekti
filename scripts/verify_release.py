"""Validate the extracted allowlisted archive before deserializing any trusted pipeline."""
from pathlib import Path
import hashlib
import ast
import xml.etree.ElementTree as ET
import json

ROOT = Path(__file__).resolve().parents[1]


def main():
    entries = (ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    names = set()
    for line in entries:
        expected, path = line.split('  ', 1)
        file = (ROOT/path).resolve()
        if ROOT not in file.parents or file in names:
            raise ValueError('Duplicate or unsafe name')
        data = file.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('Changed file: ' + path)
        if file.suffix == '.py':
            ast.parse(data, filename=path)
        if file.suffix == '.xml':
            ET.fromstring(data)
        if file.suffix == '.json':
            json.loads(data)
        names.add(file)
    print('Verified', len(names), 'SHA-256 entries and parsed Python, XML and JSON.')


if __name__ == '__main__':
    main()
