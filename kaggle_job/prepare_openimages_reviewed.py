"""Package reviewed Open Images train/validation images for the 30-epoch Kaggle job."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]


# Đọc các dòng dữ liệu từ file CSV.
def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


# Chuẩn bị gói dữ liệu theo quyết định review.
def prepare(dataset, decisions_path, attribution_path, output, allow_unreviewed_excluded=False):
    dataset, output = dataset.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    inventory = [r for r in read_csv(dataset / 'inventory.csv')
                 if r['status'] == 'candidate' and r['split'] in ('train', 'validation')]
    decisions = read_csv(decisions_path)
    attribution = read_csv(attribution_path)
    by_key = {}
    for r in decisions:
        key = (r['ImageID'], r['class_name'], r['normalized_sha256'])
        if key in by_key or r['decision'].lower().strip() not in ('accept', 'reject') or not r['reviewer'].strip():
            raise ValueError('Duplicate, incomplete, or invalid review decision')
        by_key[key] = r
    licenses = {}
    for r in attribution:
        if r['ImageID'] in licenses:
            raise ValueError('Duplicate attribution ImageID')
        licenses[r['ImageID']] = r
    if not inventory:
        raise ValueError('No train/validation candidates')
    selected = []
    excluded_unreviewed = 0
    for row in inventory:
        key = (row['ImageID'], row['class_name'], row['normalized_sha256'])
        if key not in by_key:
            if not allow_unreviewed_excluded:
                raise ValueError('Every train/validation candidate needs a review decision: ' + row['ImageID'])
            excluded_unreviewed += 1
            continue
        if by_key[key]['decision'].lower().strip() == 'reject':
            continue
        info = licenses.get(row['ImageID'], {})
        if any(not info.get(f, '').strip() for f in ('license', 'author', 'source_url')):
            raise ValueError('Missing attribution for image: ' + row['ImageID'])
        src = (dataset / row['normalized_path']).resolve()
        if not src.is_relative_to(dataset / 'images') or not src.is_file():
            raise ValueError('Missing or unsafe image path: ' + row['ImageID'])
        if hashlib.sha256(src.read_bytes()).hexdigest() != row['normalized_sha256']:
            raise ValueError('Changed image: ' + row['ImageID'])
        selected.append((row, info, by_key[key], src))
    classes = sorted({r['class_name'].lower() for r in inventory})
    if len(classes) != 18:
        raise ValueError('Expected exactly 18 classes')
    for split in ('train', 'validation'):
        if {r['class_name'].lower() for r, _, _, _ in selected if r['split'] == split} != set(classes):
            raise ValueError('Every class needs an accepted image in each split')
    for field in ('ImageID', 'sha256', 'normalized_sha256'):
        split_groups = {}
        for row, _, _, _ in selected:
            value = row[field]
            if not value or (value in split_groups and split_groups[value] != row['split']):
                raise ValueError('Missing or cross-split source identifier: ' + field)
            split_groups[value] = row['split']
    output.mkdir(parents=True)
    (output / 'dataset').mkdir()
    shutil.copytree(ROOT / 'kaggle_job/wild_animals_18', output / 'kernel')
    manifest = []
    review = []
    archive = output / 'dataset/wild-animals-18-reviewed.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for row, info, decision, src in selected:
            split = 'val' if row['split'] == 'validation' else row['split']
            cls = row['class_name'].lower()
            relative = f"{split}/{cls}/{row['ImageID']}.jpg"
            z.write(src, 'data/processed/' + relative)
            manifest.append({'id': row['ImageID'], 'split': split, 'class_slug': cls,
                             'relative_path': relative, 'sha256': row['normalized_sha256'],
                             'license': info['license'], 'author': info['author'], 'source_url': info['source_url']})
            review.append({'id': row['ImageID'], 'class_slug': cls, 'sha256': row['normalized_sha256'],
                           'decision': 'accept', 'reviewer': decision['reviewer']})
        # Ghi các dòng dữ liệu thành bảng CSV.
        def write_rows(path, records):
            import io
            buf = io.StringIO(newline='')
            writer = csv.DictWriter(buf, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
            z.writestr(path, buf.getvalue())
        write_rows('data/manifests/final_manifest.csv', manifest)
        write_rows('data/manifests/review.csv', review)
        z.writestr('configs/classes.json', json.dumps({'class_to_idx': {c: i for i, c in enumerate(classes)}}))
        z.writestr('results/dataset/final_summary.json', json.dumps({'dataset': 'openimages_18_animals_v7',
                    'review': 'individual accept only', 'review_provenance': 'see review.csv',
                    'label_quality': 'reviewed pilot, not expert verified', 'official_metrics': False,
                    'unreviewed_candidates_excluded': excluded_unreviewed,
                    'test_in_package': False, 'images': len(manifest)}))
        for rel in ('src/wildtrack/__init__.py', 'src/wildtrack/classification/__init__.py',
                    'src/wildtrack/classification/model.py', 'src/wildtrack/classification/train.py'):
            z.write(ROOT / rel, rel)
    metadata = {'title': 'Wild Animals 18 Reviewed', 'id': 'vtan2405/wild-animals-18-reviewed',
                'licenses': [{'name': 'other'}], 'description': 'Reviewed Open Images crops; per-image attribution is included in the manifest.'}
    (output / 'dataset/dataset-metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Prepared {len(manifest)} reviewed train/validation images. No test images included.')


# Đóng gói Open Images theo các quyết định review.
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--reviews', type=Path, required=True)
    p.add_argument('--attribution', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--allow-unreviewed-excluded', action='store_true',
                   help='Exclude candidates without a decision; package a clearly labeled reviewed pilot.')
    args = p.parse_args()
    prepare(args.dataset, args.reviews, args.attribution, args.output, args.allow_unreviewed_excluded)


if __name__ == '__main__':
    main()
