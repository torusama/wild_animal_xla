"""Check the actual venv with pip's offline resolver, without installing packages.

Exit 0 only when every requirement (including dependencies) is already satisfied.
No stamp file or imports of heavy libraries such as torch are needed.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    requirements = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix='wildtrack-dependencies-') as folder:
        report = Path(folder) / 'report.json'
        result = subprocess.run(
            [sys.executable, '-X', 'utf8', '-m', 'pip',
             '--disable-pip-version-check', 'install', '--dry-run', '--no-index',
             '--quiet', '--report', str(report), '-r', str(requirements)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding='utf-8', errors='replace',
        )
        if result.returncode:
            print(result.stdout.strip() or 'Offline dependency check failed.')
            return 1
        # A configured local wheel directory can resolve missing packages even
        # with --no-index. A successful dry run alone does not mean installed.
        pending = json.loads(report.read_text(encoding='utf-8'))['install']
        if pending:
            print('Packages still needed: ' + ', '.join(
                item['metadata']['name'] for item in pending))
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
