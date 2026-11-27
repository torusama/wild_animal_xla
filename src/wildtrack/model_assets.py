"""Restore selected model weights from a pinned public Kaggle dataset.

No Kaggle CLI/account is required for this public dataset. Downloads stay in a
temporary directory beside the destination and are installed only after SHA256
verification; interrupted or incorrect downloads never replace existing files.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tempfile

from wildtrack.classification.selection import scene_assets

ROOT = Path(__file__).resolve().parents[2]


# Tính SHA256 để kiểm tra nội dung file.
def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


# Tải file hoặc thư mục từ dataset Kaggle đã chọn.
def fetch_kaggle_file(handle, filename, output_dir):
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError('Missing kagglehub. Run .\\run.ps1 setup first.') from exc
    # output_dir bypasses KaggleHub's permanent cache, avoiding a second copy.
    return Path(kagglehub.dataset_download(handle, path=filename, output_dir=str(output_dir)))


# Khôi phục weights còn thiếu và xác minh SHA256.
def ensure_models(root=ROOT, *, download=fetch_kaggle_file, check_only=False):
    root = Path(root).resolve()
    config = json.loads((root/'configs/model_download.json').read_text(encoding='utf-8'))
    if config.get('schema') != 1 or config.get('provider') != 'kaggle':
        raise ValueError('Unsupported model download configuration')
    dataset = config.get('dataset', '')
    version = config.get('version')
    if not isinstance(dataset, str) or not re.fullmatch(r'[\w-]+/[\w-]+', dataset, re.ASCII):
        raise ValueError('Kaggle dataset must be owner/dataset-slug')
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError('A positive Kaggle dataset version must be pinned')
    handle = f'{dataset}/versions/{version}'
    assets = scene_assets(root)
    restored = []
    for role in ('checkpoint', 'detector'):
        destination = assets[role]
        expected = assets[role+'_sha256']
        filename = config['files'][role]
        if not isinstance(filename, str) or not filename or PurePosixPath(filename).name != filename or '\\' in filename or filename in ('.', '..'):
            raise ValueError('Model download filenames must be plain basenames')
        if destination.is_file() and sha256(destination) == expected:
            print(f'Model verified locally: {destination.name}', flush=True)
            continue
        if check_only:
            raise ValueError(f'Missing or incorrect model: {destination}')
        destination.parent.mkdir(parents=True, exist_ok=True)
        print(f'Downloading {filename} from Kaggle ({handle})...', flush=True)
        try:
            with tempfile.TemporaryDirectory(prefix='.model-download-', dir=destination.parent) as temporary:
                staging = Path(temporary)
                downloaded = Path(download(handle, filename, staging)).resolve()
                if not downloaded.is_relative_to(staging.resolve()) or not downloaded.is_file():
                    raise ValueError('Download did not return a staged model file')
                if sha256(downloaded) != expected:
                    raise ValueError(f'SHA256 mismatch for {filename}; original file preserved')
                # Same filesystem: replacement is atomic and cannot leave half a weight.
                downloaded.replace(destination)
        except Exception as exc:
            raise RuntimeError(f'Could not restore {filename}. Check the network or manually download version {version} from https://www.kaggle.com/datasets/{dataset}. Expected SHA256: {expected}') from exc
        print(f'Model downloaded and verified: {destination.name}', flush=True)
        restored.append(role)
    return restored


# Tải hoặc kiểm tra weights theo cấu hình project.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--check', action='store_true', help='Verify local weights without using the network')
    args = parser.parse_args()
    try:
        ensure_models(args.root, check_only=args.check)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
