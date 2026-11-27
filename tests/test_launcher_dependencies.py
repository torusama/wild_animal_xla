"""Exercise the launcher dependency check with real pip and local metadata."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile


CHECKER = Path(__file__).resolve().parents[1] / 'tools/check_requirements.py'
PROBE = 'wildtrack-launcher-probe'
CHILD = 'wildtrack-launcher-child'


class LauncherDependencyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.requirements = self.root / 'requirements.txt'
        self.requirements.write_text(f'{PROBE}==1.0\n', encoding='utf-8')
        self.environment = dict(os.environ, PYTHONPATH=str(self.root))

    def installed(self, name, version='1.0', dependencies=()):
        info = self.root / f'{name.replace("-", "_")}-{version}.dist-info'
        info.mkdir()
        metadata = f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n'
        metadata += ''.join(f'Requires-Dist: {item}\n' for item in dependencies)
        (info / 'METADATA').write_text(metadata, encoding='utf-8')

    def check(self):
        return subprocess.run(
            [sys.executable, '-X', 'utf8', str(CHECKER), str(self.requirements)],
            env=self.environment, capture_output=True, text=True,
            encoding='utf-8', timeout=45,
        )

    def test_installed_requirements_and_dependencies_need_no_install(self):
        self.installed(PROBE, dependencies=[f'{CHILD}>=1.0'])
        self.installed(CHILD)
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_package_is_detected(self):
        result = self.check()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(PROBE, result.stdout)

    def test_installed_incompatible_version_is_detected(self):
        self.installed(PROBE, '0.9')
        result = self.check()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(PROBE, result.stdout)

    def test_interrupted_install_with_missing_dependency_is_detected(self):
        self.installed(PROBE, dependencies=[f'{CHILD}>=1.0'])
        result = self.check()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(CHILD, result.stdout)

    def test_inactive_environment_marker_does_not_trigger_install(self):
        self.installed(PROBE)
        with self.requirements.open('a', encoding='utf-8') as stream:
            stream.write(f'{CHILD}; python_version < "2.0"\n')
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_available_local_wheel_is_not_mistaken_for_installed_package(self):
        name = PROBE.replace('-', '_')
        info = f'{name}-1.0.dist-info'
        wheel = self.root / f'{name}-1.0-py3-none-any.whl'
        with zipfile.ZipFile(wheel, 'w') as archive:
            archive.writestr(f'{info}/METADATA',
                             f'Metadata-Version: 2.1\nName: {PROBE}\nVersion: 1.0\n')
            archive.writestr(f'{info}/WHEEL',
                             'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
            archive.writestr(f'{info}/RECORD', '')
        self.environment['PIP_FIND_LINKS'] = str(self.root)
        result = self.check()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('Packages still needed:', result.stdout)
        self.assertFalse((self.root / info).exists(), 'Check must not install the wheel')


if __name__ == '__main__':
    unittest.main()
