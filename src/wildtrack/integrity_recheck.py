"""Recheck every staged JPEG against its saved hash without altering labels or splits."""
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from wildtrack.preprocess_audit import verify


# Kiểm tra lại tính toàn vẹn và trùng lặp của dữ liệu.
def main():
    root = Path(__file__).resolve().parents[2]
    stage = (root / 'data/staging').resolve()
    with (root / 'data/manifests/review.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 46500 or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Unexpected review manifest')
    paths = []
    for row in rows:
        path = (stage / row['local_name']).resolve()
        if path.parent != stage:
            raise ValueError('Invalid image path')
        paths.append((path, row['sha256']))
    counts = Counter(); split_counts = {}; issues = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for number, (row, status) in enumerate(zip(rows, pool.map(verify, paths)), 1):
            counts[status] += 1
            split_counts.setdefault(row['split'], Counter())[status] += 1
            if status != 'ok':
                issues.append({'id': row['id'], 'split': row['split'], 'class_slug': row['class_slug'],
                               'local_name': row['local_name'], 'status': status})
            if number % 5000 == 0:
                print(f'Checked {number}/{len(rows)}', flush=True)
    out = root / 'results/dataset/integrity_recheck_20261125'
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'file_issues.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'split', 'class_slug', 'local_name', 'status'])
        writer.writeheader(); writer.writerows(issues)
    summary = {'checked': len(rows), 'statuses': dict(counts), 'by_split': {k: dict(v) for k, v in split_counts.items()},
               'checks': ['exists', 'sha256 against manifest', 'JPEG', 'RGB', 'minimum 128 px',
                          'maximum 512 px', 'full image decode'],
               'limitation': 'File checks do not establish correct species labels or visible animals.'}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
