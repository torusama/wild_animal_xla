"""Download and verify the bounded Open Images train-candidate sample."""
import concurrent.futures
import csv
import hashlib
import json
import threading
import time
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/openimages_train_candidates_20261125/candidate_boxes.csv'
OUT = ROOT / 'data/openimages_train_candidates_20261125'
IMAGES = OUT / 'images'
MANIFEST = OUT / 'download_manifest.csv'
SUMMARY = OUT / 'download_summary.json'
URL_TEMPLATE = 'https://open-images-dataset.s3.amazonaws.com/train/{}.jpg'
WORKERS = 8
thread_local = threading.local()


# Tải ảnh nguồn và kiểm tra dữ liệu nhận được.
def fetch(image_id):
    session = getattr(thread_local, 'session', None)
    if session is None:
        session = requests.Session()
        thread_local.session = session

    url = URL_TEMPLATE.format(image_id)
    target = IMAGES / f'{image_id}.jpg'
    temporary = target.with_suffix('.jpg.part')
    if target.exists():
        try:
            with Image.open(target) as image:
                if image.format != 'JPEG':
                    raise ValueError(f'Expected JPEG, got {image.format}')
                image.load()
            return {'status': 'ok', 'sha256': hashlib.sha256(target.read_bytes()).hexdigest(), 'error': ''}
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            return {'status': 'error', 'sha256': '', 'error': f'Existing file is invalid: {exc}'[:500]}

    for attempt in range(3):
        try:
            digest = hashlib.sha256()
            with session.get(url, timeout=(20, 60), stream=True) as response:
                response.raise_for_status()
                with temporary.open('wb') as output:
                    for chunk in response.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            digest.update(chunk)
                            output.write(chunk)
            with Image.open(temporary) as image:
                if image.format != 'JPEG':
                    raise ValueError(f'Expected JPEG, got {image.format}')
                image.load()
            temporary.replace(target)
            return {'status': 'ok', 'sha256': digest.hexdigest(), 'error': ''}
        except (requests.RequestException, OSError, ValueError, Image.DecompressionBombError) as exc:
            if temporary.exists():
                temporary.unlink()
            if attempt == 2:
                return {'status': 'error', 'sha256': '', 'error': str(exc)[:500]}
            time.sleep(attempt + 1)


# Tải ảnh train cho bộ thử nghiệm Open Images.
def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(f'Missing candidate annotations: {SOURCE}')
    IMAGES.mkdir(parents=True, exist_ok=True)
    with SOURCE.open(encoding='utf-8', newline='') as source:
        candidates = list(csv.DictReader(source))
    if not candidates:
        raise ValueError('Candidate annotation file is empty')

    image_ids = list(dict.fromkeys(row['ImageID'] for row in candidates))
    outcomes = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(fetch, image_id): image_id for image_id in image_ids}
        for future in concurrent.futures.as_completed(futures):
            image_id = futures[future]
            outcomes[image_id] = future.result()
            if len(outcomes) % 50 == 0 or len(outcomes) == len(image_ids):
                print(f'Checked {len(outcomes)}/{len(image_ids)} images', flush=True)

    fields = list(candidates[0]) + ['image_url', 'download_status', 'sha256', 'error']
    temporary_manifest = MANIFEST.with_suffix('.csv.tmp')
    with temporary_manifest.open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in candidates:
            result = outcomes[row['ImageID']]
            writer.writerow({
                **row,
                'image_url': URL_TEMPLATE.format(row['ImageID']),
                'download_status': result['status'],
                'sha256': result['sha256'],
                'error': result['error'],
            })
    temporary_manifest.replace(MANIFEST)

    counts = {}
    for row in candidates:
        name = row['class_name']
        counts.setdefault(name, {'candidate_boxes': 0, 'downloaded_images': 0})
        counts[name]['candidate_boxes'] += 1
        if outcomes[row['ImageID']]['status'] == 'ok':
            counts[name]['downloaded_images'] += 1
    summary = {
        'source': 'Open Images train bounding-box candidates',
        'unique_images': len(image_ids),
        'downloaded_images': sum(result['status'] == 'ok' for result in outcomes.values()),
        'failed_images': sum(result['status'] != 'ok' for result in outcomes.values()),
        'image_bytes': sum((IMAGES / f'{image_id}.jpg').stat().st_size
                           for image_id, result in outcomes.items() if result['status'] == 'ok'),
        'class_counts': counts,
        'limitations': 'Candidate boxes are not manually reviewed; do not treat these images as clean labels or a final test set.',
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    if summary['failed_images']:
        raise RuntimeError(f"{summary['failed_images']} images failed; see {MANIFEST}")


if __name__ == '__main__':
    main()
