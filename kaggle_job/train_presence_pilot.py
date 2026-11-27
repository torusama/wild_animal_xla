"""Provisional Kaggle GPU fine-tuning using sequence labels, without test evaluation."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
import pandas as pd
import torch

INPUT=Path('/kaggle/input');ROOT=Path('/kaggle/working/wildtrack-presence-pilot')
if not torch.cuda.is_available(): raise RuntimeError('GPU unavailable; check Kaggle GPU quota')
if ROOT.exists():raise RuntimeError('Working directory exists; preserve existing run')
archives=list(INPUT.rglob('wildtrack-presence-pilot.zip'))
if len(archives)>1:raise RuntimeError('Attach only one pilot dataset')
if archives:
    ROOT.mkdir(parents=True)
    with zipfile.ZipFile(archives[0]) as archive:
        for item in archive.infolist():
            if not (ROOT/item.filename).resolve().is_relative_to(ROOT.resolve()):raise RuntimeError('Unsafe archive path')
        archive.extractall(ROOT)
else:
    manifests=list(INPUT.rglob('pilot_manifest.csv'))
    candidates=[p.parents[2] for p in manifests if (p.parents[2]/'configs/classes.json').is_file() and (p.parents[2]/'src/wildtrack').is_dir()]
    if len(candidates)!=1:raise RuntimeError('Attach exactly one pilot dataset')
    shutil.copytree(candidates[0],ROOT)
meta=json.loads((ROOT/'results/dataset/pilot_metadata.json').read_text())
if meta.get('label_quality')!='weak_sequence_labels' or meta.get('official_metrics') is not False:raise RuntimeError('Invalid pilot provenance')
manifest=pd.read_csv(ROOT/'data/manifests/pilot_manifest.csv',dtype={'id':str,'camera':str,'group_id':str,'sha256':str,'raw_sha256':str,'dhash':str},keep_default_na=False)
if set(manifest.pilot_role)!={'weak_train','weak_val'} or set(manifest.split)!={'train','val'}:raise RuntimeError('Unexpected split or test data present')
if manifest.id.duplicated().any() or manifest.groupby('camera').split.nunique().max()!=1 or manifest.groupby('group_id').split.nunique().max()!=1:raise RuntimeError('ID/camera/sequence leakage')
for key in ('raw_sha256','sha256','dhash'):
    if manifest[key].eq('').any() or manifest[key].duplicated().any():raise RuntimeError('Duplicate or missing '+key)
print('EXPERIMENTAL PILOT - weak sequence labels. No official test evaluation.',flush=True)
print('GPU:',torch.cuda.get_device_name(0),'image counts:',manifest.pilot_role.value_counts().to_dict(),flush=True)
environment=os.environ.copy();environment['PYTHONPATH']=str(ROOT/'src');environment['OMP_NUM_THREADS']='2'
subprocess.run([sys.executable,'-m','wildtrack.classification.train','--root',str(ROOT),'--batch-size','64','--weak-pilot'],env=environment,check=True)
print('PILOT COMPLETE. Checkpoint and history are preliminary; do not report validation as official accuracy.',flush=True)
