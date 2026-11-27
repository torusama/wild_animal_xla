"""Prepare a small, traceable Open Images wildlife sample; never edit prior data."""
import concurrent.futures
import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/openimages_pilot_20261125'
NAMES = ['Lion', 'Tiger', 'Brown bear', 'Zebra', 'Giraffe', 'Elephant', 'Rhinoceros',
         'Leopard', 'Cheetah', 'Hippopotamus', 'Antelope', 'Monkey', 'Crocodile', 'Ostrich']
CLASS_URL = 'https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv'
BOXES = ROOT / 'data/metadata/openimages_v5_validation_bbox.csv'
METADATA_URL = 'https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv'


# Chọn các bounding box theo lớp và seed cố định.
def sample_boxes():
    response = requests.get(CLASS_URL, timeout=30); response.raise_for_status()
    classes = {name: code for code, name in csv.reader(io.StringIO(response.text))}
    if not all(name in classes for name in NAMES): raise ValueError('Missing class')
    reverse = {classes[name]: name for name in NAMES}
    groups = defaultdict(dict)
    with BOXES.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            name = reverse.get(row['LabelName'])
            if not name or row['IsDepiction'] != '0' or row['IsGroupOf'] != '0': continue
            groups[name].setdefault(row['ImageID'], row)
    randomizer = random.Random(20261125)
    selected = []
    for name in NAMES:
        ids = sorted(groups[name])
        for ident in randomizer.sample(ids, min(10, len(ids))):
            selected.append({'class_name': name, **groups[name][ident]})
    return selected


# Lấy thông tin nguồn và giấy phép của ảnh.
def fetch_metadata(ids):
    response = requests.get(METADATA_URL, stream=True, timeout=60); response.raise_for_status()
    lines = (line.decode('utf-8') for line in response.iter_lines() if line)
    result = {}
    for row in csv.DictReader(lines):
        if row['ImageID'] in ids: result[row['ImageID']] = row
    if set(result) != ids: raise ValueError('Missing image metadata')
    return result


# Tải ảnh nguồn và kiểm tra dữ liệu nhận được.
def fetch(row):
    image_id = row['ImageID']; url = f'https://open-images-dataset.s3.amazonaws.com/validation/{image_id}.jpg'
    for _ in range(3):
        try:
            response = requests.get(url, timeout=45); response.raise_for_status()
            data = response.content
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                if image.format != 'JPEG': raise ValueError('Not JPEG')
            path = OUT / 'images' / (image_id + '.jpg')
            path.write_bytes(data)
            return {'status': 'ok', 'sha256': hashlib.sha256(data).hexdigest(), 'image_url': url}
        except (requests.RequestException, OSError, ValueError) as exc:
            last_error = str(exc)
    return {'status': 'error', 'sha256': '', 'image_url': url, 'error': last_error}


# Chuẩn bị mẫu Open Images nhỏ để kiểm tra ban đầu.
def main():
    if OUT.exists(): raise FileExistsError('Pilot already exists; preserve it')
    selected = sample_boxes(); ids = {r['ImageID'] for r in selected}
    print('Selected', len(selected), 'boxes and', len(ids), 'distinct validation images', flush=True)
    metadata = fetch_metadata(ids)
    OUT.mkdir(parents=True); (OUT / 'images').mkdir()
    unique = {r['ImageID']: r for r in selected}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = dict(zip(unique, pool.map(fetch, unique.values())))
    rows = []
    for row in selected:
        meta = metadata[row['ImageID']]; result = outcomes[row['ImageID']]
        rows.append({'class_name': row['class_name'], 'image_id': row['ImageID'], 'split': 'source_validation',
            'xmin': row['XMin'], 'xmax': row['XMax'], 'ymin': row['YMin'], 'ymax': row['YMax'],
            'is_occluded': row['IsOccluded'], 'is_truncated': row['IsTruncated'], 'is_depiction': row['IsDepiction'],
            'is_group': row['IsGroupOf'], 'rotation': meta['Rotation'], 'license': meta['License'],
            'author': meta['Author'], 'original_landing_url': meta['OriginalLandingURL'], **result})
    fields = sorted({key for row in rows for key in row})
    with (OUT / 'sample_manifest.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    counts = {name: sum(r['class_name'] == name and r['status'] == 'ok' for r in rows) for name in NAMES}
    summary = {'source': 'Open Images V7 bounding boxes / CVDF images', 'split': 'source_validation',
        'selection': 'seed 20261125, up to 10 distinct images per class, IsDepiction=0 and IsGroupOf=0',
        'class_counts': counts, 'image_count': len(ids), 'failed_images': sum(v['status'] != 'ok' for v in outcomes.values()),
        'limitations': 'Exploratory sample, may contain depiction/annotation errors despite flags. Not an independent test. Images are not yet approved as training data.'}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    for page in range((len(rows) + 15) // 16):
        sheet = Image.new('RGB', (1600, 1320), 'white'); draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(rows[page * 16:page * 16 + 16]):
            x, y = (i % 4) * 400, (i // 4) * 330
            draw.text((x + 4, y + 4), f"{row['class_name']} {row['image_id']}", fill='black')
            if row['status'] != 'ok': continue
            with Image.open(OUT / 'images' / (row['image_id'] + '.jpg')) as source:
                im = source.convert('RGB'); im.thumbnail((390, 280)); sheet.paste(im, (x, y + 25))
                draw.rectangle((x + float(row['xmin']) * im.width, y + 25 + float(row['ymin']) * im.height,
                                x + float(row['xmax']) * im.width, y + 25 + float(row['ymax']) * im.height),
                               outline='red', width=3)
        sheet.save(OUT / f'contact_{page + 1:02d}.jpg', quality=88)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__': main()
