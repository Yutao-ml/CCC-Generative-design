"""Read a verified image without unpacking the full collection."""
from pathlib import Path
import csv
import hashlib
import argparse
from zipfile import ZipFile


def image_bytes(root, record):
    root = Path(root).resolve()
    name = Path(record['file']).name
    path = (root / (record.get('archive') or record['file'])).resolve()
    if not path.is_relative_to(root / 'data'):
        raise ValueError('Invalid data path')
    if record.get('archive'):
        with ZipFile(path) as archive:
            if archive.namelist().count(name) != 1:
                raise ValueError('Missing or duplicate archive member')
            data = archive.read(name)
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record['sha256']:
        raise ValueError(f'Invalid image digest: {name}')
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(exist_ok=False, parents=True)
    root = Path(__file__).resolve().parents[1]
    with (root / 'data/image_index.csv').open(encoding='utf8') as stream:
        for record in csv.DictReader(stream):
            if record['group'] == 'dmegan':
                (out / Path(record['file']).name).write_bytes(image_bytes(root, record))
