import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from PIL import Image

JOB_PATH = Path(__file__).resolve().parents[1] / 'kaggle_job/wild_animals_18/train.py'
spec = importlib.util.spec_from_file_location('wild_animals_job', JOB_PATH)
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)
prepare_spec = importlib.util.spec_from_file_location('prepare_openimages', JOB_PATH.parents[1] / 'prepare_openimages_reviewed.py')
prepare_job = importlib.util.module_from_spec(prepare_spec)
prepare_spec.loader.exec_module(prepare_job)


class OpenImagesJobTests(unittest.TestCase):
    # Kiểm tra gói train cần review và không chứa tập test.
    def test_packaging_requires_review_and_excludes_test(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); dataset = root / 'candidates'; dataset.mkdir()
            rows = []; reviews = []; attribution = []
            for i, (split, cls) in enumerate((s, c) for s in ('train', 'validation', 'test') for c in sorted(job.CLASSES)):
                image_id = f'{i:016x}'
                rel = f'images/{split}/{cls}/{image_id}.jpg'
                image = dataset / rel; image.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (12, 12), (i * 4, i, 5)).save(image)
                sha = hashlib.sha256(image.read_bytes()).hexdigest()
                rows.append({'ImageID': image_id, 'class_name': cls, 'split': split, 'status': 'candidate',
                             'normalized_path': rel, 'normalized_sha256': sha, 'sha256': sha})
                reviews.append({'ImageID': image_id, 'class_name': cls, 'normalized_sha256': sha,
                                'decision': 'accept', 'reviewer': 'fixture'})
                attribution.append({'ImageID': image_id, 'license': 'fixture', 'author': 'fixture', 'source_url': 'fixture'})
            # Ghi dữ liệu giả lập để kiểm tra luồng lưu file.
            def write(path, records):
                with path.open('w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=records[0]); writer.writeheader(); writer.writerows(records)
            write(dataset / 'inventory.csv', rows)
            review_path = root / 'reviews.csv'; attribution_path = root / 'attribution.csv'
            write(review_path, reviews[1:]); write(attribution_path, attribution)
            with self.assertRaisesRegex(ValueError, 'needs a review'):
                prepare_job.prepare(dataset, review_path, attribution_path, root / 'failed')
            self.assertFalse((root / 'failed').exists())
            write(review_path, reviews)
            output = root / 'prepared'
            prepare_job.prepare(dataset, review_path, attribution_path, output)
            unpacked = root / 'unpacked'
            with zipfile.ZipFile(output / 'dataset/wild-animals-18-reviewed.zip') as archive:
                self.assertFalse(any(name.startswith('data/processed/test/') for name in archive.namelist()))
                archive.extractall(unpacked)
            self.assertEqual(len(job.validate(unpacked)), 36)

    # Kiểm tra ảnh được chấp nhận và không thay nội dung.
    def test_requires_accepted_review_and_unchanged_images(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for path in ('configs', 'results/dataset', 'data/manifests'):
                (root / path).mkdir(parents=True)
            classes = sorted(job.CLASSES)
            (root / 'configs/classes.json').write_text(json.dumps({'class_to_idx': {c: i for i, c in enumerate(classes)}}))
            summary = root / 'results/dataset/final_summary.json'
            summary.write_text(json.dumps({'dataset': 'openimages_18_animals_v7', 'review': 'individual accept only', 'official_metrics': False}))
            records = []
            for i, (split, cls) in enumerate((s, c) for s in ('train', 'val') for c in classes):
                rel = f'{split}/{cls}/{i}.jpg'
                image = root / 'data/processed' / rel
                image.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (12, 12), (i * 5, i, 3)).save(image)
                records.append({'id': str(i), 'class_slug': cls, 'split': split, 'relative_path': rel,
                                'sha256': hashlib.sha256(image.read_bytes()).hexdigest(), 'license': 'fixture',
                                'author': 'fixture', 'source_url': 'fixture'})
            manifest = root / 'data/manifests/final_manifest.csv'
            with manifest.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=records[0]); writer.writeheader(); writer.writerows(records)
            review = root / 'data/manifests/review.csv'
            # Ghi các quyết định review giả lập.
            def write_reviews(reject_first=False):
                with review.open('w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=['id', 'sha256', 'class_slug', 'decision'])
                    writer.writeheader()
                    for i, r in enumerate(records):
                        writer.writerow({'id': r['id'], 'sha256': r['sha256'], 'class_slug': r['class_slug'],
                                         'decision': 'reject' if reject_first and i == 0 else 'accept'})
            write_reviews()
            self.assertEqual(len(job.validate(root)), 36)
            write_reviews(reject_first=True)
            with self.assertRaisesRegex(ValueError, 'matching review'):
                job.validate(root)
            write_reviews()
            (root / 'data/processed' / records[0]['relative_path']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                job.validate(root)


if __name__ == '__main__':
    unittest.main()
