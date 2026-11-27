import contextlib
import io
import json
import unittest
from unittest.mock import patch

import test_training_data as fixtures
from wildtrack.dataset import main


class DatasetCommandTests(unittest.TestCase):
    # Kiểm tra lệnh dataset xuất đúng manifest và số view đã xác minh.
    def test_current_dataset_command_exports_verified_views(self):
        fixture = fixtures.TrainingDataTests(methodName='test_collects_current_training_views_and_validates_hashes')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        root = fixture.root
        fixture.provenance.update(model_version='fixture', training_notebook={'url': 'fixture'})
        fixture.write('configs', 'training_provenance.json', fixture.provenance)
        output = root / 'results/current'
        with patch('sys.argv', ['dataset', '--root', str(root), '--output', str(output)]):
            with contextlib.redirect_stdout(io.StringIO()):
                main()
        summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['training_views'], fixture.provenance['training_views'])
        self.assertEqual(summary['known_source_splits'], {'train': 3, 'val': 3})
        self.assertFalse(summary['independent_test'])
        self.assertEqual(len((output / 'training_views.csv').read_text().splitlines()), 16)
        self.assertTrue((output / 'class_counts.csv').is_file())
