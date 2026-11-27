"""Prepare an auditable, provisional Open Images crop dataset; never claim reviewed labels."""
import argparse
import collections
import concurrent.futures
import csv
import hashlib
import itertools
import json
from pathlib import Path

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/openimages_18_animals_v7'
SPLITS = ('train', 'validation', 'test')


# Tính độ chồng lấp giữa hai bounding box.
def overlap(a, b):
    ax1, ax2, ay1, ay2 = (float(a[k]) for k in ('XMin', 'XMax', 'YMin', 'YMax'))
    bx1, bx2, by1, by2 = (float(b[k]) for k in ('XMin', 'XMax', 'YMin', 'YMax'))
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union if union else 0.0


# Chuẩn hóa crop Open Images để đưa vào review.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('workers must be between 1 and 8')
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    with (SOURCE / 'dataset_manifest.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or set(r['split'] for r in rows) != set(SPLITS):
        raise ValueError('Unexpected source manifest')
    for field in ('ImageID', 'sha256'):
        split_by_key = collections.defaultdict(set)
        for row in rows:
            if not row[field]:
                raise ValueError(f'Missing {field}')
            split_by_key[row[field]].add(row['split'])
        if any(len(splits) > 1 for splits in split_by_key.values()):
            raise ValueError(f'Cross-split {field} detected')

    groups = collections.defaultdict(list)
    for index, row in enumerate(rows):
        groups[row['ImageID']].append((index, row))
    excluded = collections.defaultdict(set)
    conflicts = []
    for group in groups.values():
        for (i, a), (j, b) in itertools.combinations(group, 2):
            if a['class_name'] != b['class_name']:
                iou = overlap(a, b)
                if iou >= 0.8:
                    excluded[i].add('cross_class_box_iou_ge_0.8')
                    excluded[j].add('cross_class_box_iou_ge_0.8')
                    conflicts.append({'ImageID': a['ImageID'], 'split': a['split'],
                                      'class_a': a['class_name'], 'class_b': b['class_name'],
                                      'box_iou': round(iou, 6)})

    output.mkdir(parents=True)
    # Kiểm tra và chuẩn hóa crop ứng viên từ ảnh nguồn.
    def process(item):
        index, row = item
        if index in excluded:
            return index, {'status': 'excluded', 'reason': ';'.join(sorted(excluded[index]))}
        try:
            src = (SOURCE / row['crop_path']).resolve()
            if not src.is_relative_to(SOURCE.resolve()):
                raise ValueError('crop path outside source dataset')
            with Image.open(src) as im:
                im.load()
                im = ImageOps.exif_transpose(im).convert('RGB')
                if min(im.size) < 32:
                    return index, {'status': 'excluded', 'reason': 'crop_dimension_under_32'}
                im.thumbnail((512, 512), Image.Resampling.LANCZOS)
                rel = Path('images') / row['split'] / row['class_name'].lower() / (row['ImageID'] + '.jpg')
                target = output / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                im.save(target, format='JPEG', quality=95)
            return index, {'status': 'candidate', 'reason': '', 'normalized_path': rel.as_posix(),
                           'normalized_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                           'width': im.width, 'height': im.height}
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            return index, {'status': 'excluded', 'reason': 'image_error: ' + str(exc)[:200]}

    outcomes = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, (index, result) in enumerate(pool.map(process, enumerate(rows)), 1):
            outcomes[index] = result
            if n % 500 == 0 or n == len(rows):
                print(f'Processed {n}/{len(rows)}', flush=True)
    for i, row in enumerate(rows):
        row.update(outcomes[i])
        row['review_status'] = 'unreviewed'
    fields = list(rows[0])
    for field in ('status', 'reason', 'normalized_path', 'normalized_sha256', 'width', 'height', 'review_status'):
        if field not in fields:
            fields.append(field)
    with (output / 'inventory.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (output / 'conflicts.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['ImageID', 'split', 'class_a', 'class_b', 'box_iou'])
        writer.writeheader()
        writer.writerows(conflicts)
    candidates = [r for r in rows if r['status'] == 'candidate']
    counts = collections.Counter((r['class_name'], r['split']) for r in candidates)
    classes = sorted({r['class_name'] for r in rows})
    hashes = collections.defaultdict(set)
    for row in candidates:
        hashes[row['normalized_sha256']].add(row['split'])
    cross_split = sum(len(splits) > 1 for splits in hashes.values())
    summary = {'status': 'provisional_unreviewed_not_training_ready', 'source_rows': len(rows),
               'candidate_rows': len(candidates), 'excluded_rows': len(rows) - len(candidates),
               'conflicting_box_pairs': len(conflicts), 'cross_split_normalized_sha256': cross_split,
               'counts_by_class_split': {c: {s: counts[c, s] for s in SPLITS} for c in classes},
               'normalization': 'RGB JPEG quality 95, maximum dimension 512, aspect ratio preserved',
               'notes': ['Labels have not been reviewed.', 'Exact hashes do not detect near duplicates.',
                         'Crop labels and backgrounds still require review.',
                         'Original image licenses must be checked before redistribution.']}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
