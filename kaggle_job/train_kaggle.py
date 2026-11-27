"""Kaggle entry point. Input is a manually reviewed and finalized dataset."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pandas as pd
import torch

INPUT = Path('/kaggle/input')
ROOT = Path('/kaggle/working/wildtrack')
archives = list(INPUT.rglob('wildtrack-reviewed-bundle.zip'))
if len(archives) > 1:
    raise RuntimeError('Multiple reviewed dataset archives found; attach only the intended version.')
if not torch.cuda.is_available():
    raise RuntimeError('Kaggle GPU is unavailable. Enable an accelerator and check account quota.')
if ROOT.exists():
    raise RuntimeError('Working directory already exists; preserve previous outputs.')
if archives:
    ROOT.mkdir(parents=True)
    with zipfile.ZipFile(archives[0]) as archive:
        for member in archive.infolist():
            if not (ROOT/member.filename).resolve().is_relative_to(ROOT.resolve()):
                raise RuntimeError('Unsafe archive path')
        archive.extractall(ROOT)
else:
    # Kaggle may mount uploaded ZIP contents already extracted.
    manifests=list(INPUT.rglob('final_manifest.csv'))
    candidates=[p.parents[2] for p in manifests if (p.parents[2]/'configs/classes.json').is_file() and (p.parents[2]/'src/wildtrack').is_dir()]
    if len(candidates)!=1:
        raise RuntimeError('Attach exactly one reviewed dataset, containing the archive or its extracted contents.')
    shutil.copytree(candidates[0],ROOT)

manifest=pd.read_csv(ROOT/'data/manifests/final_manifest.csv',dtype={'id':str,'camera':str,'group_id':str,'raw_sha256':str,'sha256':str,'dhash':str},keep_default_na=False)
if manifest.id.duplicated().any() or manifest.groupby('camera').split.nunique().max()!=1 or manifest.groupby('group_id').split.nunique().max()!=1:
    raise RuntimeError('Dataset has duplicate IDs or split leakage')
for key in ('raw_sha256','sha256','dhash'):
    if manifest[key].eq('').any() or manifest[key].duplicated().any():
        raise RuntimeError(f'Dataset has missing or duplicate {key}')

print('Device:',torch.cuda.get_device_name(0),flush=True)
print('Dataset split counts:',manifest.split.value_counts().to_dict(),flush=True)
environment=os.environ.copy()
environment['PYTHONPATH']=str(ROOT/'src')
subprocess.run([sys.executable,'-m','wildtrack.classification.train','--root',str(ROOT),'--batch-size','64'],env=environment,check=True)
subprocess.run([sys.executable,'-m','wildtrack.classification.evaluate','--root',str(ROOT)],env=environment,check=True)
print('Outputs: /kaggle/working/wildtrack/models and /kaggle/working/wildtrack/results/classifier',flush=True)
