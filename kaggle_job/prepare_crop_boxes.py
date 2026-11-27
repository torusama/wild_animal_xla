"""Extract precomputed MegaDetector boxes for the existing weak train/val pilot only."""
import csv
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'data/metadata/python_deps'))
import ijson


# Chuẩn bị thông tin bounding box cho thí nghiệm crop.
def main():
    with (ROOT / 'data/kaggle_presence_pilot_20261124/pilot_manifest.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    wanted = {row['id']: row for row in rows}
    if len(wanted) != len(rows) or len(rows) != 27900 or {r['pilot_role'] for r in rows} != {'weak_train', 'weak_val'}:
        raise ValueError('Unexpected weak pilot manifest')
    detections = {}
    for source, archive in [('nonser', 'megadetector_nonser_rde.zip'), ('ser', 'megadetector_ser_rde.zip')]:
        ids = {ident for ident, row in wanted.items() if row['md_source'] == source}
        print(f'Scanning {source}: {len(ids)} requested', flush=True)
        with zipfile.ZipFile(ROOT / 'data/metadata' / archive) as z:
            with z.open(z.namelist()[0]) as stream:
                for entry in ijson.items(stream, 'images.item', use_float=True):
                    ident = entry['file']
                    if ident not in ids:
                        continue
                    if ident in detections:
                        raise ValueError('Duplicate detector ID: ' + ident)
                    if entry.get('failure') or 'detections' not in entry:
                        raise ValueError('Missing detector results: ' + ident)
                    boxes = [d for d in entry['detections'] if d.get('category') == '1' and d.get('conf', 0) >= .2]
                    boxes.sort(key=lambda d: d['conf'], reverse=True)
                    if boxes:
                        box = boxes[0]['bbox']
                        if len(box) != 4 or not all(0 <= v <= 1 for v in box) or box[2] <= 0 or box[3] <= 0:
                            raise ValueError('Invalid box: ' + ident)
                        detections[ident] = (float(boxes[0]['conf']), *map(float, box))
                    else:
                        detections[ident] = None
        print(f'Found so far: {len(detections)} / {len(rows)}', flush=True)
    if set(detections) != set(wanted):
        raise ValueError(f'Missing detector entries: {len(set(wanted) - set(detections))}')
    out = ROOT / 'data/kaggle_crop_pilot_20261125'
    out.mkdir(exist_ok=False)
    with (out / 'pilot_boxes.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'split', 'class_slug', 'confidence', 'x', 'y', 'w', 'h'])
        for row in rows:
            writer.writerow([row['id'], row['split'], row['class_slug'], *(detections[row['id']] or ['', '', '', '', ''])])
    summary = {split: {'images': sum(r['split'] == split for r in rows),
                       'with_box': sum(r['split'] == split and detections[r['id']] is not None for r in rows)}
               for split in ('train', 'val')}
    (out / 'box_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
