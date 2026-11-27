"""Download a balanced, box-annotated 18-class Open Images training sample."""
import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import random
import shutil
import threading
import time
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/openimages_18_animals_v7'
SELECTION = OUT / 'selection_manifest.csv'
MANIFEST = OUT / 'dataset_manifest.csv'
SUMMARY = OUT / 'summary.json'
CLASS_URL = 'https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv'
TRAIN_BOXES_URL = 'https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv'
IMAGE_URL = 'https://open-images-dataset.s3.amazonaws.com/train/{}.jpg'
CLASSES = [
    'Antelope', 'Camel', 'Cheetah', 'Crocodile', 'Deer', 'Dolphin',
    'Elephant', 'Giraffe', 'Leopard', 'Lion', 'Lizard', 'Monkey',
    'Penguin', 'Rabbit', 'Squirrel', 'Snake', 'Tiger', 'Whale',
]
SPLIT_RATIOS = {'train': 70, 'validation': 15, 'test': 15}
SEED = 20261125
MAX_IMAGE_BYTES = 40 * 1024 * 1024
thread_local = threading.local()


# Tra mã nhãn Open Images cho các lớp mục tiêu.
def class_ids():
    print('Checking the Open Images class list...', flush=True)
    response = requests.get(CLASS_URL, timeout=(20, 60))
    response.raise_for_status()
    names = {name: code for code, name in csv.reader(io.StringIO(response.text))}
    missing = [name for name in CLASSES if name not in names]
    if missing:
        raise ValueError(f'Open Images has no exact boxable class for: {", ".join(missing)}')
    return {names[name]: name for name in CLASSES}


# Gán split ổn định theo định danh ảnh.
def split_for_image(image_id):
    value = int.from_bytes(hashlib.sha256(f'{SEED}:{image_id}'.encode()).digest()[:8], 'big') % 100
    if value < SPLIT_RATIOS['train']:
        return 'train'
    if value < SPLIT_RATIOS['train'] + SPLIT_RATIOS['validation']:
        return 'validation'
    return 'test'


# Liệt kê các lớp động vật cần lấy từ Open Images.
def targets(per_class):
    return {
        'train': int(per_class * SPLIT_RATIOS['train'] / 100),
        'validation': int(per_class * SPLIT_RATIOS['validation'] / 100),
        'test': per_class - int(per_class * SPLIT_RATIOS['train'] / 100)
        - int(per_class * SPLIT_RATIOS['validation'] / 100),
    }


# Lập kế hoạch chọn và tải ảnh theo từng lớp.
def plan(per_class):
    print('Preparing the 30-class sample plan from Open Images train annotations...', flush=True)
    reverse = class_ids()
    target_counts = targets(per_class)
    reservoirs = {name: {split: [] for split in SPLIT_RATIOS} for name in CLASSES}
    candidate_counts = {name: {split: 0 for split in SPLIT_RATIOS} for name in CLASSES}
    seen = {name: set() for name in CLASSES}
    randomizers = {
        (name, split): random.Random(f'{SEED}:{name}:{split}')
        for name in CLASSES for split in SPLIT_RATIOS
    }
    rows_seen = 0

    print('Streaming train box annotations; this can take several minutes. No images are downloaded yet.',
          flush=True)
    with requests.get(TRAIN_BOXES_URL, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        lines = (line.decode('utf-8') for line in response.iter_lines() if line)
        for row in csv.DictReader(lines):
            rows_seen += 1
            name = reverse.get(row['LabelName'])
            if (name is None or row['IsDepiction'] != '0' or row['IsGroupOf'] != '0'
                    or row['ImageID'] in seen[name]):
                continue
            try:
                box = [float(row[key]) for key in ('XMin', 'XMax', 'YMin', 'YMax')]
            except ValueError:
                continue
            if not (0 <= box[0] < box[1] <= 1 and 0 <= box[2] < box[3] <= 1):
                continue

            image_id = row['ImageID']
            seen[name].add(image_id)
            split = split_for_image(image_id)
            candidate_counts[name][split] += 1
            bucket = reservoirs[name][split]
            quota = target_counts[split]
            if len(bucket) < quota:
                bucket.append(row)
            else:
                index = randomizers[(name, split)].randrange(candidate_counts[name][split])
                if index < quota:
                    bucket[index] = row

            if rows_seen % 250000 == 0:
                ready = sum(
                    len(reservoirs[name][split]) >= target_counts[split]
                    for name in CLASSES for split in SPLIT_RATIOS
                )
                print(f'Scanned {rows_seen:,} annotation rows; {ready}/{len(CLASSES) * 3} class-splits ready',
                      flush=True)
            if all(len(reservoirs[name][split]) >= target_counts[split]
                   for name in CLASSES for split in SPLIT_RATIOS):
                break

    shortages = {
        name: {
            split: {'found': candidate_counts[name][split], 'needed': quota}
            for split, quota in target_counts.items()
            if candidate_counts[name][split] < quota
        }
        for name in CLASSES
    }
    shortages = {name: values for name, values in shortages.items() if values}
    if shortages:
        raise RuntimeError(
            'Not enough suitable boxes for the requested split sizes; no images were downloaded. '
            + json.dumps(shortages, ensure_ascii=False)
        )

    print('All class quotas are available; saving the sample plan before downloading images.', flush=True)
    selected = []
    for name in CLASSES:
        for split in SPLIT_RATIOS:
            for row in reservoirs[name][split]:
                selected.append({
                    **row,
                    'class_name': name,
                    'split': split,
                    'source_split': 'train',
                })
    return selected, rows_seen, candidate_counts


# Đọc kế hoạch hiện có hoặc tạo kế hoạch mới.
def load_or_plan(per_class):
    if SELECTION.exists():
        with SELECTION.open(encoding='utf-8', newline='') as source:
            selected = list(csv.DictReader(source))
        expected = per_class * len(CLASSES)
        if len(selected) != expected:
            raise ValueError(f'{SELECTION} has {len(selected)} rows; expected {expected}')
        return selected
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f'Output directory already contains files: {OUT}')

    selected, rows_seen, candidate_counts = plan(per_class)
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(selected[0])
    temporary = SELECTION.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    temporary.replace(SELECTION)
    (OUT / 'plan_summary.json').write_text(json.dumps({
        'classes': CLASSES,
        'per_class': per_class,
        'split_targets': targets(per_class),
        'annotation_rows_scanned': rows_seen,
        'candidate_counts_by_class_split': candidate_counts,
        'selection': 'seeded reservoir sample; IsDepiction=0; IsGroupOf=0; one box per image and class',
    }, indent=2), encoding='utf-8')
    return selected


# Tải ảnh và ghi lại nguồn cùng mã băm.
def download_image(image_id):
    session = getattr(thread_local, 'session', None)
    if session is None:
        session = requests.Session()
        thread_local.session = session

    split = split_for_image(image_id)
    target = OUT / 'images' / split / f'{image_id}.jpg'
    temporary = target.with_suffix('.jpg.part')
    if target.exists():
        try:
            with Image.open(target) as image:
                if image.format not in ('JPEG', 'MPO'):
                    raise ValueError(f'Expected JPEG or MPO, got {image.format}')
                image.load()
            return {'status': 'ok', 'sha256': hashlib.sha256(target.read_bytes()).hexdigest(), 'error': ''}
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            return {'status': 'error', 'sha256': '', 'error': f'Existing file is invalid: {exc}'[:500]}

    target.parent.mkdir(parents=True, exist_ok=True)
    url = IMAGE_URL.format(image_id)
    for attempt in range(3):
        try:
            digest = hashlib.sha256()
            size = 0
            with session.get(url, timeout=(20, 60), stream=True) as response:
                response.raise_for_status()
                with temporary.open('wb') as output:
                    for chunk in response.iter_content(chunk_size=256 * 1024):
                        if chunk:
                            size += len(chunk)
                            if size > MAX_IMAGE_BYTES:
                                raise ValueError(f'Image exceeds {MAX_IMAGE_BYTES} bytes')
                            digest.update(chunk)
                            output.write(chunk)
            with Image.open(temporary) as image:
                if image.format not in ('JPEG', 'MPO'):
                    raise ValueError(f'Expected JPEG or MPO, got {image.format}')
                image.load()
            temporary.replace(target)
            return {'status': 'ok', 'sha256': digest.hexdigest(), 'error': ''}
        except (requests.RequestException, OSError, ValueError, Image.DecompressionBombError) as exc:
            if temporary.exists():
                temporary.unlink()
            if attempt == 2:
                return {'status': 'error', 'sha256': '', 'error': str(exc)[:500]}
            time.sleep(attempt + 1)


# Chuẩn hóa tên lớp để dùng trong đường dẫn.
def class_slug(name):
    return name.lower().replace(' ', '_')


# Cắt vùng đối tượng theo bounding box.
def crop_box(row):
    image_path = OUT / 'images' / row['split'] / f"{row['ImageID']}.jpg"
    target = OUT / 'crops' / row['split'] / class_slug(row['class_name']) / f"{row['ImageID']}.jpg"
    if target.exists():
        try:
            with Image.open(target) as image:
                image.load()
            return {'status': 'ok', 'path': str(target.relative_to(OUT)), 'error': ''}
        except (OSError, Image.DecompressionBombError) as exc:
            return {'status': 'error', 'path': '', 'error': f'Existing crop is invalid: {exc}'[:500]}

    try:
        with Image.open(image_path) as source:
            source.load()
            width, height = source.size
            x_min, x_max, y_min, y_max = [
                float(row[key]) for key in ('XMin', 'XMax', 'YMin', 'YMax')
            ]
            left, right = x_min * width, x_max * width
            top, bottom = y_min * height, y_max * height
            pad_x, pad_y = (right - left) * 0.05, (bottom - top) * 0.05
            bounds = (
                max(0, int(left - pad_x)),
                max(0, int(top - pad_y)),
                min(width, int(right + pad_x + 0.5)),
                min(height, int(bottom + pad_y + 0.5)),
            )
            if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
                raise ValueError('Bounding box produces an empty crop')
            crop = source.convert('RGB').crop(bounds)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.jpg.part')
        crop.save(temporary, format='JPEG', quality=95)
        temporary.replace(target)
        return {'status': 'ok', 'path': str(target.relative_to(OUT)), 'error': ''}
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        return {'status': 'error', 'path': '', 'error': str(exc)[:500]}


# Lập kế hoạch và tải dữ liệu Open Images cho các lớp đã chọn.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-class', type=int, default=500)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if args.per_class < 10 or args.workers < 1 or args.workers > 8:
        parser.error('--per-class must be >= 10 and --workers must be between 1 and 8')

    print(f'Target: {args.per_class} images for each of {len(CLASSES)} classes; '
          f'split targets: {targets(args.per_class)}.', flush=True)
    selected = load_or_plan(args.per_class)
    image_ids = list(dict.fromkeys(row['ImageID'] for row in selected))
    print(f'Selected {len(selected):,} labeled crops from {len(image_ids):,} unique images.',
          flush=True)
    estimated_bytes = (len(image_ids) * 800_000 + len(selected) * 400_000
                       + 1024 * 1024 * 1024)
    free_bytes = shutil.disk_usage(ROOT).free
    if free_bytes < estimated_bytes:
        raise OSError(
            f'Need about {estimated_bytes / 1e9:.1f} GB free for this sample; '
            f'only {free_bytes / 1e9:.1f} GB is available.'
        )

    print('Starting image downloads...', flush=True)
    outcomes = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_image, image_id): image_id for image_id in image_ids}
        for future in concurrent.futures.as_completed(futures):
            image_id = futures[future]
            outcomes[image_id] = future.result()
            if len(outcomes) % 100 == 0 or len(outcomes) == len(image_ids):
                print(f'Downloaded/checked {len(outcomes):,}/{len(image_ids):,} images', flush=True)

    print('Creating classifier crops...', flush=True)
    crop_outcomes = {}
    for index, row in enumerate(selected, 1):
        image_id = row['ImageID']
        if outcomes[image_id]['status'] != 'ok':
            crop_outcomes[(row['class_name'], image_id)] = {
                'status': 'error', 'path': '', 'error': 'Source image download failed'
            }
        else:
            crop_outcomes[(row['class_name'], image_id)] = crop_box(row)
        if index % 500 == 0 or index == len(selected):
            print(f'Created/checked {index:,}/{len(selected):,} crops', flush=True)

    manifest_fields = list(selected[0]) + [
        'image_url', 'image_path', 'download_status', 'sha256', 'download_error',
        'crop_path', 'crop_status', 'crop_error',
    ]
    temporary_manifest = MANIFEST.with_suffix('.csv.tmp')
    with temporary_manifest.open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=manifest_fields)
        writer.writeheader()
        for row in selected:
            image_id = row['ImageID']
            result = outcomes[image_id]
            crop_result = crop_outcomes[(row['class_name'], image_id)]
            writer.writerow({
                **row,
                'image_url': IMAGE_URL.format(image_id),
                'image_path': str(Path('images') / row['split'] / f'{image_id}.jpg'),
                'download_status': result['status'],
                'sha256': result['sha256'],
                'download_error': result['error'],
                'crop_path': crop_result['path'],
                'crop_status': crop_result['status'],
                'crop_error': crop_result['error'],
            })
    temporary_manifest.replace(MANIFEST)

    counts = {
        name: {
            split: sum(row['class_name'] == name and row['split'] == split
                       and crop_outcomes[(name, row['ImageID'])]['status'] == 'ok'
                       for row in selected)
            for split in SPLIT_RATIOS
        }
        for name in CLASSES
    }
    summary = {
        'classes': CLASSES,
        'requested_images_per_class': args.per_class,
        'split_targets': targets(args.per_class),
        'unique_images': len(image_ids),
        'verified_images': sum(result['status'] == 'ok' for result in outcomes.values()),
        'failed_images': sum(result['status'] != 'ok' for result in outcomes.values()),
        'failed_crops': sum(result['status'] != 'ok' for result in crop_outcomes.values()),
        'downloaded_bytes': sum(
            (OUT / 'images' / split_for_image(image_id) / f'{image_id}.jpg').stat().st_size
            for image_id, result in outcomes.items()
            if result['status'] == 'ok'
        ),
        'verified_rows_by_class_split': counts,
        'quality_note': 'Labels are not manually reviewed; IsDepiction and IsGroupOf boxes are excluded, but toys or incorrect labels can remain.',
        'license_note': 'Open Images images have per-image license/attribution information; check it before redistribution.',
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    if summary['failed_images'] or summary['failed_crops']:
        raise RuntimeError(
            f"{summary['failed_images']} images and {summary['failed_crops']} crops failed; "
            f"rerun to retry, see {MANIFEST}"
        )


if __name__ == '__main__':
    main()
