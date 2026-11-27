"""Scan a bounded portion of Open Images train annotations for a small pilot."""
import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import requests

from wildtrack.openimages_pilot import CLASS_URL, NAMES, ROOT

BOX_URL = 'https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv'
MAX_BYTES = 700 * 1024 * 1024
TARGET = 80


# Lập danh sách ảnh train cần review.
def main():
    response = requests.get(CLASS_URL, timeout=30); response.raise_for_status()
    classes = {name: code for code, name in csv.reader(io.StringIO(response.text))}
    reverse = {classes[name]: name for name in NAMES}
    candidates = defaultdict(dict)
    out = ROOT / 'data/openimages_train_candidates_20261125'
    if out.exists(): raise FileExistsError('Candidate directory already exists')
    out.mkdir(parents=True)
    seen_bytes = 0; lines_seen = 0; stop_reason = 'end_of_file'
    with requests.get(BOX_URL, stream=True, timeout=(30, 90)) as response:
        response.raise_for_status()
        lines = (line.decode('utf-8') for line in response.iter_lines() if line)
        for row in csv.DictReader(lines):
            lines_seen += 1
            seen_bytes += sum(len(value) for value in row.values()) + len(row)
            name = reverse.get(row['LabelName'])
            if name and len(candidates[name]) < TARGET and row['IsDepiction'] == '0' and row['IsGroupOf'] == '0':
                try: area = (float(row['XMax']) - float(row['XMin'])) * (float(row['YMax']) - float(row['YMin']))
                except ValueError: continue
                if area >= .01:
                    candidates[name].setdefault(row['ImageID'], {'class_name': name, **row})
            if lines_seen % 500000 == 0:
                print('Rows', lines_seen, 'approx MB', round(seen_bytes / 1e6), 'counts',
                      {name: len(candidates[name]) for name in NAMES}, flush=True)
                if all(len(candidates[name]) >= TARGET for name in NAMES):
                    stop_reason = 'target_reached'; break
                if seen_bytes >= MAX_BYTES:
                    stop_reason = 'byte_limit'; break
    rows = [row for name in NAMES for row in candidates[name].values()]
    if not rows: raise RuntimeError('No candidates found')
    with (out / 'candidate_boxes.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {'counts': {name: len(candidates[name]) for name in NAMES}, 'max_per_class': TARGET,
        'rows_scanned': lines_seen, 'approx_bytes_scanned': seen_bytes, 'stop_reason': stop_reason,
        'filters': 'IsDepiction=0, IsGroupOf=0, bbox area >= 1%',
        'limitation': 'First matching annotation rows, not random or a full class census. Boxes can still include toys or be wrong; no image downloaded or label approved.'}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__': main()
