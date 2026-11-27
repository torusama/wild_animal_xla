"""Run the real PowerShell launcher against a slow/failing fake Uvicorn."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
POWERSHELL = shutil.which('powershell')


@unittest.skipUnless(POWERSHELL and sys.platform == 'win32', 'Windows PowerShell integration')
class LauncherStartupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='wildtrack launcher ')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        shutil.copyfile(ROOT / 'run.ps1', self.root / 'run.ps1')
        scripts = self.root / '.venv/Scripts'
        scripts.mkdir(parents=True)
        shutil.copyfile(ROOT / '.venv/Scripts/python.exe', scripts / 'python.exe')
        (scripts.parent / 'pyvenv.cfg').write_text(
            f'home = {Path(sys._base_executable).parent}\n'
            'include-system-site-packages = false\n', encoding='utf-8')
        (self.root / 'tools').mkdir()
        (self.root / 'tools/check_requirements.py').write_text(
            "import os, sys\n"
            "print('Dependency check executed', flush=True)\n"
            "sys.exit(int(os.environ.get('TEST_DEPENDENCY_EXIT', '0')))\n")
        self.module('pip', "import sys\nprint('INSTALL FAILED', flush=True)\nsys.exit(5)\n")
        self.module('uvicorn', '''
import os
import sys
import time
assert os.environ['WILDTRACK_PRELOAD_MODEL'] == '1'
port = sys.argv[sys.argv.index('--port') + 1:]
port = port[-1]  # the user's final --port override
print(f'INFO: Uvicorn running on http://127.0.0.1:{port} (Press CTRL+C to quit)', file=sys.stderr, flush=True)
print('INFO: Waiting for application startup.', file=sys.stderr, flush=True)
print('DOWNLOADING MODEL', flush=True)
time.sleep(float(os.environ.get('TEST_STARTUP_DELAY', '0')))
if os.environ.get('TEST_STARTUP_FAILURE'):
    print('ERROR: Model download failed', file=sys.stderr, flush=True)
    print('ERROR: Application startup failed. Exiting.', file=sys.stderr, flush=True)
    sys.exit(7)
print('MODELS LOADED', flush=True)
print('INFO: Application startup complete.', file=sys.stderr, flush=True)
time.sleep(.2)
if os.environ.get('TEST_RELOAD'):
    print('INFO: Waiting for application startup.', file=sys.stderr, flush=True)
    time.sleep(.2)
    print('MODELS RELOADED', flush=True)
    print('INFO: Application startup complete.', file=sys.stderr, flush=True)
    time.sleep(.2)
sys.exit(int(os.environ.get('TEST_SERVER_EXIT', '0')))
''')
        self.environment = dict(os.environ)

    def module(self, name, code):
        folder = self.root / 'src' / name
        folder.mkdir(parents=True)
        (folder / '__init__.py').write_text('')
        (folder / '__main__.py').write_text(code, encoding='utf-8')

    def launch(self, *args):
        return subprocess.run(
            [POWERSHELL, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
             '-File', str(self.root / 'run.ps1'), *args],
            cwd=self.root, env=self.environment, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
            timeout=35,
        )

    def test_link_waits_for_models_and_uses_actual_port(self):
        result = self.launch('app', '--port', '9863')
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(result.stdout.count('http://'), 1, result.stdout)
        self.assertIn('Open http://127.0.0.1:9863', result.stdout)
        self.assertLess(result.stdout.index('MODELS LOADED'), result.stdout.index('READY -'))
        self.assertLess(result.stdout.index('Application startup complete.'), result.stdout.index('READY -'))
        self.assertNotIn('Uvicorn running on', result.stdout)

    def test_silent_startup_reports_activity_before_ready(self):
        self.environment['TEST_STARTUP_DELAY'] = '11'
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn('Still working:', result.stdout)
        self.assertLess(result.stdout.index('Still working:'), result.stdout.index('READY -'))

    def test_model_failure_never_announces_a_web_link(self):
        self.environment['TEST_STARTUP_FAILURE'] = '1'
        result = self.launch()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn('Model download failed', result.stdout)
        self.assertNotIn('READY -', result.stdout)
        self.assertNotIn('http://', result.stdout)

    def test_server_exit_code_is_preserved(self):
        self.environment['TEST_SERVER_EXIT'] = '7'
        result = self.launch()
        self.assertEqual(result.returncode, 7, result.stdout)

    def test_reload_reports_ready_again_after_models_reload(self):
        self.environment['TEST_RELOAD'] = '1'
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(result.stdout.count('READY -'), 2, result.stdout)
        self.assertLess(result.stdout.index('MODELS RELOADED'), result.stdout.rindex('READY -'))

    def test_failed_install_stops_before_server_start(self):
        self.environment['TEST_DEPENDENCY_EXIT'] = '1'
        result = self.launch()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn('INSTALL FAILED', result.stdout)
        self.assertNotIn('DOWNLOADING MODEL', result.stdout)
        self.assertNotIn('READY -', result.stdout)


if __name__ == '__main__':
    unittest.main()
