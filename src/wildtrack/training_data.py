"""Chuẩn bị và kiểm tra đúng dữ liệu của model ConvNeXt đang được chọn."""
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

from wildtrack.model_assets import sha256


# Đọc manifest JSON theo đường dẫn trong project.
def read_manifest(root, relative):
    return json.loads((Path(root) / relative).read_text(encoding='utf-8'))


# Khôi phục backup đã xác minh, không ghi đè file khác nội dung.
def restore_training_backup(root, backup):
    root = Path(root).resolve()
    backup = Path(backup).resolve()
    provenance = read_manifest(root, 'configs/training_provenance.json')
    if sha256(backup) != provenance['dataset_backup']['sha256']:
        raise ValueError('SHA256 của backup không khớp dataset đã chọn')
    restored = 0
    with zipfile.ZipFile(backup) as archive:
        index = json.loads(archive.read('BACKUP_INDEX.json'))['files']
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(index) | {'BACKUP_INDEX.json'}:
            raise ValueError('Danh sách file backup không khớp chỉ mục')
        for name, info in index.items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or '..' in relative.parts or '\\' in name:
                raise ValueError('Đường dẫn không hợp lệ trong backup')
            if name == 'DATASET_README.txt':
                continue
            if not name.startswith(('data/', 'docs/dataset_sources/')):
                raise ValueError('Backup chứa file ngoài phạm vi dataset')
            target = (root / name).resolve()
            if not target.is_relative_to(root):
                raise ValueError('File khôi phục nằm ngoài project')
            if target.exists():
                if not target.is_file() or sha256(target) != info['sha256']:
                    raise ValueError(f'File hiện có khác backup: {name}')
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.tmp', delete=False) as output:
                temporary = Path(output.name)
                try:
                    with archive.open(name) as source:
                        shutil.copyfileobj(source, output)
                except BaseException:
                    output.close()
                    temporary.unlink(missing_ok=True)
                    raise
            try:
                if temporary.stat().st_size != info['bytes'] or sha256(temporary) != info['sha256']:
                    raise ValueError(f'File backup bị lỗi: {name}')
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
            restored += 1
    return restored


# Lập danh sách tight crop, context crop, detector crop và Unknown dùng để train.
def training_items(root):
    root = Path(root).resolve()
    context = 'data/openimages_context_20261126'
    mapping = read_manifest(root, f'{context}/classes.json')['class_to_idx']
    if sorted(mapping.values()) != list(range(len(mapping))) or 'unknown' in mapping:
        raise ValueError('Mapping lớp mục tiêu không hợp lệ')
    original = read_manifest(root, f'{context}/manifest.json')
    detector = 'data/detector_crop_review_20261126'
    decisions = read_manifest(root, f'{detector}/all_decisions.json')
    excluded = {(row['id'], row['class_slug']) for row in decisions if row.get('exclude_source_from_train')}
    rows = []

    # Thêm một view và giữ định danh nguồn để kiểm tra rò rỉ giữa các split.
    def add(row, base, path, expected, label, kind, raw):
        if row['split'] not in ('train', 'val'):
            raise ValueError('Dữ liệu train/val chứa split ngoài phạm vi')
        target = (root / base / path).resolve()
        if not target.is_relative_to((root / base).resolve()):
            raise ValueError('Ảnh nằm ngoài thư mục manifest')
        rows.append(dict(id=row['id'], split=row['split'], class_name=label,
                         class_index=mapping[label] if label in mapping else len(mapping),
                         kind=kind, relative_path=target.relative_to(root).as_posix(),
                         sha256=expected, raw_sha256=raw))

    source_rows = {(row['id'], row['class_slug']): row for row in original}
    if len(source_rows) != len(original):
        raise ValueError('Trùng định danh nguồn trong manifest')
    for row in original:
        key = (row['id'], row['class_slug'])
        if key in excluded:
            if row['split'] != 'train':
                raise ValueError('Không được loại nguồn validation')
            continue
        label = row['class_slug']
        if label not in mapping:
            raise ValueError('Nhãn không có trong mapping')
        add(row, context, row['tight_path'], row['sha256'], label, 'known_tight', row['raw_sha256'])
        if row['split'] == 'train':
            add(row, context, row['context_path'], row['context_sha256'], label, 'known_context', row['raw_sha256'])
    for row in read_manifest(root, f'{detector}/detector_overlay.json'):
        source = source_rows[(row['id'], row['class_slug'])]
        if (row['decision'] != 'accept' or row['split'] != source['split']
                or row['source_raw_sha256'] != source['raw_sha256']):
            raise ValueError('Detector crop không khớp nguồn đã review')
        add(row, detector, row['path'], row['sha256'], row['class_slug'], 'known_detector', row['source_raw_sha256'])
    for base, name in [('data/kaggle_open_set_20261126', 'unknown_manifest.json'),
                       ('data/kaggle_diverse_unknown_20261126', 'diverse_unknown_manifest.json')]:
        for row in read_manifest(root, f'{base}/{name}'):
            if row['decision'] != 'accept' or not row.get('reviewer'):
                raise ValueError('Mẫu Unknown chưa được review')
            add(row, base, row['path'], row['sha256'], 'unknown', 'unknown', row['raw_sha256'])
    return rows


# Kiểm tra hash ảnh và ngăn cùng một nguồn xuất hiện ở cả train lẫn validation.
def validate_training_items(root, rows):
    root = Path(root).resolve()
    splits = {}
    views = set()
    for row in rows:
        key = (row['split'], row['relative_path'])
        if key in views:
            raise ValueError('Trùng view trong tập dữ liệu')
        views.add(key)
        raw = row['raw_sha256']
        if not raw or (raw in splits and splits[raw] != row['split']):
            raise ValueError('Rò rỉ nguồn ảnh giữa train và validation')
        splits[raw] = row['split']
        path = (root / row['relative_path']).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha256(path) != row['sha256']:
            raise ValueError(f'Ảnh thiếu hoặc sai SHA256: {row["relative_path"]}')
    actual = dict(Counter(f'{row["split"]}:{row["kind"]}' for row in rows))
    expected = read_manifest(root, 'configs/training_provenance.json')['training_views']
    if actual != expected:
        raise ValueError(f'Số view không khớp model đã chọn: {actual}')
    return actual
