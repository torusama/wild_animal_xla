"""Repeat the weak-label pilot for 50 full epochs, selecting best validation F1."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import torch

INPUT=Path('/kaggle/input')
ROOT=Path('/kaggle/working/wildtrack-pilot-50')
EXPECTED_TRAIN_SHA='8f58b3b9bda64085b4ca11b26363076694a3c64600928c3d09a2735b6d944b54'
if not torch.cuda.is_available():raise RuntimeError('Kaggle GPU unavailable')
if ROOT.exists():raise RuntimeError('Output directory already exists')
manifests=list(INPUT.rglob('pilot_manifest.csv'))
candidates=[p.parents[2] for p in manifests if (p.parents[2]/'configs/classes.json').is_file() and (p.parents[2]/'src/wildtrack/classification/train.py').is_file() and (p.parents[2]/'data/processed').is_dir()]
if len(candidates)!=1:raise RuntimeError(f'Expected one extracted pilot dataset; found {len(candidates)}')
source=candidates[0]
trainer=(source/'src/wildtrack/classification/train.py').read_bytes()
if hashlib.sha256(trainer).hexdigest()!=EXPECTED_TRAIN_SHA:raise RuntimeError('Input training code differs from verified pilot')
text=trainer.decode('utf-8')
if text.count('args.epochs<=30')!=1:raise RuntimeError('Unexpected epoch limit in training code')
text=text.replace('args.epochs<=30','args.epochs<=50')
meta=json.loads((source/'results/dataset/pilot_metadata.json').read_text(encoding='utf-8'))
if meta.get('label_quality')!='weak_sequence_labels' or meta.get('official_metrics') is not False:raise RuntimeError('Invalid weak-label provenance')
manifest=pd.read_csv(source/'data/manifests/pilot_manifest.csv',dtype={'id':str,'camera':str,'group_id':str,'sha256':str,'raw_sha256':str,'dhash':str},keep_default_na=False)
if set(manifest.pilot_role)!={'weak_train','weak_val'} or set(manifest.split)!={'train','val'}:raise RuntimeError('Unexpected split or test data present')
if manifest.id.duplicated().any() or manifest.groupby('camera').split.nunique().max()!=1 or manifest.groupby('group_id').split.nunique().max()!=1:raise RuntimeError('ID/camera/sequence leakage')
for key in ('raw_sha256','sha256','dhash'):
    if manifest[key].eq('').any() or manifest[key].duplicated().any():raise RuntimeError('Duplicate or missing '+key)
counts=manifest.groupby(['pilot_role','class_slug']).size()
if (counts.loc['weak_train']!=800).any() or (counts.loc['weak_val']!=100).any() or len(counts.loc['weak_train'])!=31 or len(counts.loc['weak_val'])!=31:raise RuntimeError('Unexpected class counts')
ROOT.mkdir(parents=True)
for folder in ('configs','src/wildtrack/classification','data/manifests','results/dataset'):(ROOT/folder).mkdir(parents=True,exist_ok=True)
shutil.copy2(source/'configs/classes.json',ROOT/'configs/classes.json')
shutil.copy2(source/'data/manifests/pilot_manifest.csv',ROOT/'data/manifests/pilot_manifest.csv')
shutil.copy2(source/'results/dataset/pilot_metadata.json',ROOT/'results/dataset/pilot_metadata.json')
shutil.copy2(source/'src/wildtrack/__init__.py',ROOT/'src/wildtrack/__init__.py')
for file in (source/'src/wildtrack/classification').glob('*.py'):
    shutil.copy2(file,ROOT/'src/wildtrack/classification'/file.name)
(ROOT/'src/wildtrack/classification/train.py').write_text(text,encoding='utf-8')
processed=ROOT/'data/processed'
processed.symlink_to(source/'data/processed',target_is_directory=True)
provenance={'original_train_sha256':EXPECTED_TRAIN_SHA,'patched_train_sha256':hashlib.sha256(text.encode()).hexdigest(),'change':'allow 50 epochs in weak pilot','max_epochs':50,'patience':50,'selection':'validation macro-F1, weak labels','dataset':str(source),'seed':42,'test_evaluated':False}
(ROOT/'results/dataset/run_50_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
print('WEAK-LABEL PILOT: 50 epochs, best checkpoint by weak validation macro-F1; no official test.',flush=True)
print('GPU:',torch.cuda.get_device_name(0),'counts:',manifest.pilot_role.value_counts().to_dict(),flush=True)
environment=os.environ.copy();environment['PYTHONPATH']=str(ROOT/'src');environment['OMP_NUM_THREADS']='2'
try:
    subprocess.run([sys.executable,'-m','wildtrack.classification.train','--root',str(ROOT),'--batch-size','64','--epochs','50','--patience','50','--weak-pilot'],env=environment,check=True)
finally:
    # Remove only our own symlink; the Kaggle input dataset remains untouched.
    if processed.is_symlink():processed.unlink()
print('50-EPOCH PILOT COMPLETE. Validation is weak-labelled; test has not been evaluated.',flush=True)
