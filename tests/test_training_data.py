from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from wildtrack.training_data import restore_training_backup, training_items, validate_training_items


class TrainingDataTests(unittest.TestCase):
    # Tạo dataset nhỏ có đủ các loại view để kiểm tra pipeline mới.
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.context = 'data/openimages_context_20261126'
        self.detector = 'data/detector_crop_review_20261126'
        self.original = []
        self.mapping = {'lion': 0, 'tiger': 1, 'giraffe': 2}
        for split in ('train', 'val'):
            for name in self.mapping:
                ident = f'{split}-{name}'
                tight = f'tight/{ident}.jpg'
                context = f'context/{ident}.jpg'
                self.original.append(dict(id=ident, split=split, class_slug=name, tight_path=tight,
                                          context_path=context, sha256=self.image(self.context, tight),
                                          context_sha256=self.image(self.context, context),
                                          raw_sha256=hashlib.sha256(ident.encode()).hexdigest()))
        self.write(self.context, 'classes.json', {'class_to_idx': self.mapping})
        self.write(self.context, 'manifest.json', self.original)
        overlays = []
        for split in ('train', 'val'):
            source = next(row for row in self.original if row['id'] == f'{split}-lion')
            path = f'images/{split}-lion.jpg'
            overlays.append(dict(id=source['id'], class_slug='lion', split=split,
                                 source_raw_sha256=source['raw_sha256'], decision='accept',
                                 path=path, sha256=self.image(self.detector, path)))
        self.write(self.detector, 'all_decisions.json', overlays)
        self.write(self.detector, 'detector_overlay.json', overlays)
        for folder, manifest in [('data/kaggle_open_set_20261126', 'unknown_manifest.json'),
                                 ('data/kaggle_diverse_unknown_20261126', 'diverse_unknown_manifest.json')]:
            unknown = []
            for split in ('train', 'val'):
                ident = folder.rsplit('/', 1)[-1] + '-' + split
                path = f'images/{split}.jpg'
                unknown.append(dict(id=ident, split=split, decision='accept', reviewer='fixture',
                                    path=path, sha256=self.image(folder, path),
                                    raw_sha256=hashlib.sha256(ident.encode()).hexdigest()))
            self.write(folder, manifest, unknown)
        rows = training_items(self.root)
        counts = dict(Counter(f'{row["split"]}:{row["kind"]}' for row in rows))
        self.provenance = {'training_views': counts, 'dataset_backup': {}}
        self.write('configs', 'training_provenance.json', self.provenance)

    # Lưu một ảnh giả và trả SHA256 tương ứng.
    def image(self, base, relative):
        path = self.root / base / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        content = (base + '/' + relative).encode()
        path.write_bytes(content)
        return hashlib.sha256(content).hexdigest()

    # Ghi JSON vào đúng cấu trúc dataset của test.
    def write(self, base, name, value):
        path = self.root / base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    # Kiểm tra đủ tight, context, detector và Unknown với đúng split.
    def test_collects_current_training_views_and_validates_hashes(self):
        rows = training_items(self.root)
        self.assertEqual(len(rows), 15)
        self.assertEqual(validate_training_items(self.root, rows), self.provenance['training_views'])
        self.assertEqual({row['class_index'] for row in rows}, {0, 1, 2, 3})

    # Chặn cùng nguồn ảnh xuất hiện ở hai tập dữ liệu.
    def test_rejects_cross_split_source_leakage(self):
        rows = training_items(self.root)
        train = next(row for row in rows if row['split'] == 'train')
        next(row for row in rows if row['split'] == 'val')['raw_sha256'] = train['raw_sha256']
        with self.assertRaisesRegex(ValueError, 'train'):
            validate_training_items(self.root, rows)

    # Phát hiện ảnh bị thay đổi và mẫu Unknown chưa được review.
    def test_rejects_modified_image_and_unreviewed_unknown(self):
        rows = training_items(self.root)
        (self.root / rows[0]['relative_path']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            validate_training_items(self.root, rows)
        path = self.root / 'data/kaggle_open_set_20261126/unknown_manifest.json'
        unknown = json.loads(path.read_text())
        unknown[0]['decision'] = 'pending'
        path.write_text(json.dumps(unknown))
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            training_items(self.root)

    # Khôi phục file thiếu và từ chối ghi đè file khác nội dung.
    def test_backup_restore_verifies_index_and_preserves_conflicting_file(self):
        content = b'accepted image'
        archive_path = self.root / 'backup.zip'
        name = 'data/current/image.jpg'
        index = {name: {'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}}
        with zipfile.ZipFile(archive_path, 'w') as archive:
            archive.writestr(name, content)
            archive.writestr('BACKUP_INDEX.json', json.dumps({'files': index}))
        self.provenance['dataset_backup']['sha256'] = hashlib.sha256(archive_path.read_bytes()).hexdigest()
        self.write('configs', 'training_provenance.json', self.provenance)
        self.assertEqual(restore_training_backup(self.root, archive_path), 1)
        self.assertEqual(restore_training_backup(self.root, archive_path), 0)
        target = self.root / name
        target.write_bytes(b'my existing file')
        with self.assertRaises(ValueError):
            restore_training_backup(self.root, archive_path)
        self.assertEqual(target.read_bytes(), b'my existing file')

    # Từ chối backup không đúng SHA256 đã chọn trong cấu hình.
    def test_rejects_unrecognized_backup(self):
        archive_path = self.root / 'backup.zip'
        archive_path.write_bytes(b'not accepted')
        self.provenance['dataset_backup']['sha256'] = '0' * 64
        self.write('configs', 'training_provenance.json', self.provenance)
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            restore_training_backup(self.root, archive_path)
