"""Compare predeclared filter settings on identical IDs and checkpoint.

Save the study config before any test evaluation; never tune filters on test.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from wildtrack.classification.model import Predictor
from wildtrack.processing.filters import FilterConfig, apply_filters


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--config',type=Path,required=True,help='JSON of named FilterConfig dictionaries chosen using validation')
    p.add_argument('--split',choices=['val','test'],default='val')
    args=p.parse_args();root=args.root.resolve()
    config=json.loads(args.config.read_text(encoding='utf-8'))
    if 'original' in config: raise ValueError('original is reserved for the identity baseline')
    filters={'original':FilterConfig(),**{k:FilterConfig(**v) for k,v in config.items()}}
    out=root/'results/filter_study'/args.split
    if out.exists(): raise FileExistsError('Preserve existing study; choose a new experiment root to rerun')
    predictor=Predictor(root/'models/best.pt')
    manifest=pd.read_csv(root/'data/manifests/final_manifest.csv',keep_default_na=False)
    selected=manifest[manifest.split==args.split]
    if selected.empty: raise ValueError('No finalized data for the requested split')
    rows=[]
    for item in selected.itertuples():
        with Image.open(root/'data/processed'/item.relative_path) as im: original=np.asarray(im.convert('RGB'))
        for name,setting in filters.items():
            start=time.perf_counter();image=apply_filters(original,setting);filter_ms=(time.perf_counter()-start)*1000
            prediction=predictor.predict(image)
            rows.append(dict(id=item.id,true=int(item.class_index),condition=name,predicted=prediction['class_id'],confidence=prediction['confidence'],filter_ms=filter_ms,inference_ms=prediction['inference_ms']))
    table=pd.DataFrame(rows);baseline=table[table.condition=='original'].set_index('id').predicted
    summary=[]
    for name,group in table.groupby('condition'):
        summary.append(dict(condition=name,accuracy=accuracy_score(group.true,group.predicted),macro_f1=f1_score(group.true,group.predicted,labels=list(range(len(predictor.classes))),average='macro',zero_division=0),prediction_flip_rate=float((group.set_index('id').predicted!=baseline).mean()),filter_ms_mean=group.filter_ms.mean(),inference_ms_mean=group.inference_ms.mean()))
    out.mkdir(parents=True)
    table.to_csv(out/'predictions.csv',index=False);pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')


if __name__=='__main__': main()
