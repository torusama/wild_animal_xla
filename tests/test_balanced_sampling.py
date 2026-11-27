import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn

from wildtrack.classification.train import balanced_sampler, main


class BalancedSamplingTests(unittest.TestCase):
    # Kiểm tra lấy mẫu cân bằng khi số ảnh mỗi lớp khác nhau.
    def test_imbalanced_classes_receive_equal_expected_weight(self):
        targets = [0] * 100 + [1] * 300
        sampler, counts = balanced_sampler(targets, 2, seed=42)
        self.assertEqual(counts, [100, 300])
        self.assertEqual(len(sampler), len(targets))
        self.assertTrue(sampler.replacement)
        weights = sampler.weights
        self.assertAlmostEqual(float(weights[:100].sum()), float(weights[100:].sum()))
        draws = list(sampler)
        self.assertGreater(len(set(draws)), 0)
        self.assertEqual(draws, list(balanced_sampler(targets, 2, seed=42)[0]))

    # Kiểm tra dữ liệu trống hoặc thiếu lớp bị từ chối.
    def test_empty_or_missing_classes_are_rejected(self):
        for targets, count in [([], 2), ([0, 0], 2), ([0, 2], 2), ([-1, 0], 2)]:
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                balanced_sampler(targets, count)

    # Kiểm tra huấn luyện đủ epoch và ghi cấu hình cân bằng.
    def test_training_records_balancing_and_runs_complete_epochs(self):
        class TinyModel(nn.Module):
            # Khởi tạo dữ liệu và cấu hình cho đối tượng.
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(3, 2)

            # Tính đầu ra của mạng từ tensor đầu vào.
            def forward(self, images):
                return self.fc(images.mean(dim=(2, 3)))

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for path in ('configs', 'data/manifests', 'results/dataset'):
                (root / path).mkdir(parents=True)
            (root / 'configs/classes.json').write_text(json.dumps({'class_to_idx': {'a': 0, 'b': 1}}))
            (root / 'data/manifests/final_manifest.csv').touch()
            (root / 'results/dataset/final_summary.json').touch()
            for split, name, count in [('train', 'a', 1), ('train', 'b', 3),
                                       ('val', 'a', 1), ('val', 'b', 1)]:
                folder = root / 'data/processed' / split / name
                folder.mkdir(parents=True)
                for i in range(count):
                    Image.new('RGB', (20, 20), (i * 40, 20, 10)).save(folder / f'{i}.jpg')
            argv = ['train', '--root', str(root), '--epochs', '2', '--patience', '2',
                    '--batch-size', '2', '--balanced-sampling']
            with patch.object(sys, 'argv', argv), patch('wildtrack.classification.train.build_model',
                                                      side_effect=lambda *a, **kw: TinyModel()), \
                    contextlib.redirect_stdout(io.StringIO()):
                main()
            config = json.loads((root / 'results/classifier/training_config.json').read_text())
            self.assertTrue(config['balanced_sampling'])
            self.assertEqual(config['train_class_counts'], {'a': 1, 'b': 3})
            self.assertEqual(len((root / 'results/classifier/history.csv').read_text().splitlines()), 3)
            self.assertTrue((root / 'models/best.pt').is_file())


if __name__ == '__main__':
    unittest.main()
