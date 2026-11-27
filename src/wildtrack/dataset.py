"""Khôi phục, xác minh và thống kê dữ liệu train của WildTrack Vision."""
import argparse
import json
from pathlib import Path

import pandas as pd

from wildtrack.training_data import read_manifest, restore_training_backup, training_items, validate_training_items


# Kiểm tra dataset hiện tại và xuất manifest các view đã xác minh.
def prepare_dataset(root, *, backup=None, output=None):
    root = Path(root).resolve()
    if backup is not None:
        restore_training_backup(root, backup)
    rows = training_items(root)
    counts = validate_training_items(root, rows)
    table = pd.DataFrame(rows)
    sources = read_manifest(root, 'data/openimages_context_20261126/manifest.json')
    provenance = read_manifest(root, 'configs/training_provenance.json')
    summary = dict(model_version=provenance['model_version'],
                   training_notebook=provenance['training_notebook']['url'],
                   known_source_splits=pd.Series([row['split'] for row in sources]).value_counts().to_dict(),
                   training_views=counts, independent_test=False,
                   review='Nhãn đã qua AI review, chưa phải xác minh chuyên gia')
    destination = Path(output).resolve() if output is not None else root / 'results/dataset_current'
    destination.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination / 'training_views.csv', index=False)
    table[table.kind.isin(['known_tight', 'unknown'])].groupby(['class_name', 'split']).size().unstack(fill_value=0).to_csv(destination / 'class_counts.csv')
    (destination / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


# Chạy kiểm tra dataset bằng CLI và tùy chọn khôi phục từ backup.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--backup', type=Path, help='ZIP backup hiện tại cần khôi phục trước khi kiểm tra')
    parser.add_argument('--output', type=Path, help='Thư mục lưu manifest và thống kê')
    args = parser.parse_args()
    try:
        summary = prepare_dataset(args.root, backup=args.backup, output=args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Không chuẩn bị được dataset: {exc}\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
