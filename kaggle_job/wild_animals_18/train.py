"""Kaggle job for 18 reviewed Open Images classes; train 30 epochs, no test evaluation."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pandas as pd
import torch

INPUT = Path('/kaggle/input')
ROOT = Path('/kaggle/working/wild-animals-18')
CLASSES = {'antelope', 'camel', 'cheetah', 'crocodile', 'deer', 'dolphin', 'elephant',
           'giraffe', 'leopard', 'lion', 'lizard', 'monkey', 'penguin', 'rabbit',
           'snake', 'squirrel', 'tiger', 'whale'}


# Kiểm tra dữ liệu và điều kiện đầu vào trước khi chạy.
def validate(root):
    summary = json.loads((root / 'results/dataset/final_summary.json').read_text(encoding='utf-8'))
    if summary.get('review') != 'individual accept only' or summary.get('dataset') != 'openimages_18_animals_v7' or summary.get('official_metrics') is not False:
        raise ValueError('Expected a reviewed Open Images 18-class dataset')
    mapping = json.loads((root / 'configs/classes.json').read_text(encoding='utf-8'))['class_to_idx']
    if set(mapping) != CLASSES or sorted(mapping.values()) != list(range(len(CLASSES))):
        raise ValueError('Unexpected class mapping')
    manifest = pd.read_csv(root / 'data/manifests/final_manifest.csv', dtype=str, keep_default_na=False)
    review = pd.read_csv(root / 'data/manifests/review.csv', dtype=str, keep_default_na=False)
    if manifest.empty or not set(manifest.split).issubset({'train', 'val'}) or set(manifest.split) != {'train', 'val'}:
        raise ValueError('Package must contain train and validation only')
    if set(manifest.class_slug) != CLASSES or not all(set(g.class_slug) == CLASSES for _, g in manifest.groupby('split')):
        raise ValueError('Each class must appear in train and validation')
    for field in ('id', 'sha256'):
        if manifest[field].eq('').any() or manifest.groupby(field).split.nunique().max() != 1:
            raise ValueError(f'Missing or cross-split duplicate {field}')
    if manifest[['id', 'class_slug']].duplicated().any():
        raise ValueError('Duplicate image and class')
    accepted = review.loc[review.decision.str.lower().str.strip().eq('accept'), ['id', 'sha256', 'class_slug']]
    if accepted.duplicated().any() or len(manifest.merge(accepted, on=['id', 'sha256', 'class_slug'], how='inner')) != len(manifest):
        raise ValueError('Every image must have a matching review decision')
    if any(manifest[field].eq('').any() for field in ('license', 'author', 'source_url')):
        raise ValueError('Image attribution information is incomplete')
    image_root = (root / 'data/processed').resolve()
    expected = set()
    for row in manifest.itertuples(index=False):
        parts = Path(row.relative_path).parts
        if len(parts) != 3 or parts[:2] != (row.split, row.class_slug):
            raise ValueError('Image path does not match its split and class')
        image = (image_root / row.relative_path).resolve()
        if not image.is_relative_to(image_root) or not image.is_file():
            raise ValueError('Image file is missing or outside dataset')
        if hashlib.sha256(image.read_bytes()).hexdigest() != row.sha256:
            raise ValueError('Image hash mismatch')
        if image in expected:
            raise ValueError('Duplicate image path')
        expected.add(image)
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
    present = {p.resolve() for p in image_root.rglob('*') if p.is_file() and p.suffix.lower() in extensions}
    if present != expected:
        raise ValueError('Image directory and reviewed manifest differ')
    return manifest


# Huấn luyện model theo dữ liệu và cấu hình đầu vào.
def main():
    archives = list(INPUT.rglob('wild-animals-18-reviewed.zip'))
    if len(archives) > 1:
        raise RuntimeError('Attach exactly one reviewed Open Images bundle')
    if not torch.cuda.is_available():
        raise RuntimeError('Enable a Kaggle GPU before running this job')
    if ROOT.exists():
        raise FileExistsError(ROOT)
    if archives:
        ROOT.mkdir(parents=True)
        with zipfile.ZipFile(archives[0]) as bundle:
            for member in bundle.infolist():
                if not (ROOT / member.filename).resolve().is_relative_to(ROOT.resolve()):
                    raise ValueError('Unsafe archive path')
            bundle.extractall(ROOT)
    else:
        manifests = list(INPUT.rglob('final_manifest.csv'))
        candidates = [p.parents[2] for p in manifests
                      if (p.parents[2] / 'configs/classes.json').is_file()
                      and (p.parents[2] / 'src/wildtrack/classification/train.py').is_file()]
        if len(candidates) != 1:
            raise RuntimeError('Attach exactly one reviewed Open Images bundle')
        shutil.copytree(candidates[0], ROOT)
    manifest = validate(ROOT)
    print('REVIEWED PILOT: AI visual review is not expert verification; metrics are not official.', flush=True)
    print('Train/validation counts:', manifest.split.value_counts().to_dict(), flush=True)
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'src')
    subprocess.run([sys.executable, '-m', 'wildtrack.classification.train', '--root', str(ROOT),
                    '--epochs', '30', '--patience', '30', '--batch-size', '64',
                    '--balanced-sampling'], env=env, check=True)
    print('Finished 30 epochs; test was not evaluated.', flush=True)


if __name__ == '__main__':
    main()
