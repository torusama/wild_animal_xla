"""Restore web demo images/videos from a pinned public Kaggle directory."""
import argparse
import json
from pathlib import Path
import tempfile

from wildtrack.model_assets import ROOT, fetch_kaggle_file, sha256


# Khôi phục ảnh video mẫu và kiểm tra từng file.
def ensure_samples(root=ROOT, *, download=fetch_kaggle_file, check_only=False):
    root = Path(root).resolve()
    config = json.loads((root/'configs/sample_download.json').read_text(encoding='utf-8'))
    if (config.get('schema') != 1 or config.get('provider') != 'kaggle'
            or config.get('dataset') != 'vtan2405/wildtrack-ai-lab03-demo-media'
            or type(config.get('version')) is not int or config['version'] < 1):
        raise ValueError('Invalid pinned sample dataset configuration')
    files = config['files']
    if not isinstance(files, dict) or not files:
        raise ValueError('Empty sample file manifest')
    for name, info in files.items():
        if (Path(name).name != name or '\\' in name or '/' in name or ':' in name
                or Path(name).suffix not in ('.jpg', '.mp4')
                or type(info.get('bytes')) is not int or info['bytes'] < 1
                or not isinstance(info.get('sha256'), str) or len(info['sha256']) != 64):
            raise ValueError('Invalid sample file manifest')
    destination = (root/'web/samples').resolve()
    if not destination.is_relative_to(root):
        raise ValueError('Sample destination outside project')
    pending = [name for name,info in files.items()
               if not (destination/name).is_file()
               or (destination/name).stat().st_size != info['bytes']
               or sha256(destination/name) != info['sha256']]
    if not pending:
        print(f'All {len(files)} demo images/videos verified locally.', flush=True)
        return []
    if check_only:
        raise ValueError(f'Missing or incorrect demo media: {", ".join(pending)}')
    handle = f"{config['dataset']}/versions/{config['version']}"
    directory = config.get('directory')
    if directory != 'web-demo-media':
        raise ValueError('Unexpected sample directory name')
    destination.mkdir(parents=True, exist_ok=True)
    print(f'Downloading web demo media from Kaggle ({handle})...', flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix='.sample-download-', dir=destination) as folder:
            staging = Path(folder)
            downloaded = Path(download(handle, directory, staging)).resolve()
            if not downloaded.is_relative_to(staging.resolve()) or not downloaded.is_dir():
                raise ValueError('Download did not return a staged media directory')
            names = {path.relative_to(downloaded).as_posix() for path in downloaded.rglob('*') if path.is_file()}
            if names != set(files):
                raise ValueError('Demo directory contains unexpected/missing files')
            for name, info in files.items():
                path = downloaded/name
                if not path.resolve().is_relative_to(downloaded):
                    raise ValueError('Sample outside downloaded directory')
                if path.stat().st_size != info['bytes'] or sha256(path) != info['sha256']:
                    raise ValueError(f'Demo media SHA256 mismatch: {name}')
            # Verify the complete directory before installing any of its files.
            for name in pending:
                target = destination/name
                if not target.resolve().is_relative_to(destination):
                    raise ValueError('Sample target outside sample directory')
                (downloaded/name).replace(target)
    except Exception as exc:
        raise RuntimeError('Could not restore web demo media. Check the network or download version '
                           f"{config['version']} from https://www.kaggle.com/datasets/{config['dataset']}") from exc
    print(f'Installed and verified {len(pending)} demo media files.', flush=True)
    return pending


# Tải hoặc kiểm tra ảnh video mẫu của web.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    try:
        ensure_samples(args.root, check_only=args.check)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':main()
