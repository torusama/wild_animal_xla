"""The launcher must finish restoring and loading models before serving."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import wildtrack.api as api


class StartupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / 'configs').mkdir()
        for name in ('model', 'sample'):
            (root / f'configs/{name}_download.json').write_text('{}')
        self.events = []
        for name, replacement in (
            ('ROOT', root),
            ('ensure_models', lambda *args: self.events.append('weights')),
            ('ensure_samples', lambda *args: self.events.append('media')),
            ('get_predictor', lambda: self.events.append('predictor')),
            ('analysis_store', Mock(return_value=Mock(
                recover_interrupted=lambda: self.events.append('store')))),
        ):
            mock = patch.object(api, name, replacement)
            mock.start()
            self.addCleanup(mock.stop)

    def test_launcher_preloads_after_downloads_before_serving(self):
        with patch.dict(os.environ, WILDTRACK_PRELOAD_MODEL='1'):
            with TestClient(api.app) as client:
                self.assertEqual(self.events, ['weights', 'media', 'predictor', 'store'])
                self.assertEqual(client.get('/api/dev-version').status_code, 200)

    def test_preload_failure_prevents_startup(self):
        with patch.dict(os.environ, WILDTRACK_PRELOAD_MODEL='1'):
            with patch.object(api, 'get_predictor', side_effect=RuntimeError('YOLO failed')):
                with self.assertRaisesRegex(RuntimeError, 'YOLO failed'):
                    with TestClient(api.app):
                        self.fail('A failed model must not start serving')
        self.assertEqual(self.events, ['weights', 'media'])

    def test_direct_api_keeps_optional_lazy_loading(self):
        with patch.dict(os.environ, WILDTRACK_PRELOAD_MODEL='0'):
            with TestClient(api.app):
                self.assertEqual(self.events, ['weights', 'media', 'store'])


if __name__ == '__main__':
    unittest.main()
