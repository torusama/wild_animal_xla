"""Quarantine individually reviewed candidate crops while preserving an audit trail."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path


# Cách ly các mẫu không đạt điều kiện chọn dữ liệu.
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    p.add_argument('decisions', type=Path)
    args = p.parse_args()
    root = args.dataset.resolve()
    inventory = root / 'inventory.csv'
    with inventory.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    with args.decisions.open(encoding='utf-8-sig', newline='') as f:
        decisions = list(csv.DictReader(f))
    by_key = {(r['ImageID'], r['class_name']): r for r in rows}
    if len(by_key) != len(rows):
        raise ValueError('Duplicate ImageID/class in inventory')
    selected = []
    seen = set()
    for d in decisions:
        key = (d['ImageID'], d['class_name'])
        if key in seen or not d['reason']:
            raise ValueError(f'Duplicate or missing reason for {key}')
        seen.add(key)
        row = by_key[key]
        src = (root / row['normalized_path']).resolve()
        if row['status'] != 'candidate' or not src.is_relative_to(root / 'images'):
            raise ValueError(f'Not an eligible candidate: {key}')
        if hashlib.sha256(src.read_bytes()).hexdigest() != row['normalized_sha256']:
            raise ValueError(f'File changed since normalization: {key}')
        target = root / 'quarantine' / row['split'] / row['class_name'].lower() / src.name
        if target.exists():
            raise FileExistsError(target)
        selected.append((row, d, src, target))
    for row, decision, src, target in selected:
        target.parent.mkdir(parents=True, exist_ok=True)
        src.rename(target)
        row.update(status='excluded', reason=decision['reason'],
                   normalized_path=target.relative_to(root).as_posix(),
                   review_status='codex_visual_reject')
    temporary = inventory.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(inventory)
    summary_path = root / 'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    candidates = [r for r in rows if r['status'] == 'candidate']
    counts = collections.Counter((r['class_name'], r['split']) for r in candidates)
    summary['candidate_rows'] = len(candidates)
    summary['excluded_rows'] = len(rows) - len(candidates)
    summary['visual_quarantined_rows'] = sum(r['review_status'] == 'codex_visual_reject' for r in rows)
    for name, splits in summary['counts_by_class_split'].items():
        for split in splits:
            splits[split] = counts[name, split]
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Quarantined {len(selected)} crops. Remaining candidates: {len(candidates)}')


if __name__ == '__main__':
    main()
