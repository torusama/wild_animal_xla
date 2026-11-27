"""Compare predeclared filter settings on identical IDs and checkpoint.

Save the study config before any test evaluation; never tune filters on test.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from wildtrack.classification.model import Predictor
from wildtrack.classification.selection import scene_assets, verify_scene_assets
from wildtrack.processing.filters import FilterConfig, apply_filters


# So sánh các filter trên cùng dữ liệu và checkpoint.
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--config',type=Path,required=True,help='JSON of named FilterConfig dictionaries chosen using validation')
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--manifest',type=Path,help='CSV: id,split,relative_path,class_name; or context manifest JSON')
    p.add_argument('--image-root',type=Path,help='Base directory for manifest image paths')
    p.add_argument('--scene',action='store_true',help='Evaluate detector + classifier on full scenes')
    p.add_argument('--output',type=Path,help='New output directory; existing experiments are preserved')
    args=p.parse_args();root=args.root.resolve()
    config=json.loads(args.config.read_text(encoding='utf-8'))
    if 'original' in config: raise ValueError('original is reserved for the identity baseline')
    filters={'original':FilterConfig(),**{k:FilterConfig(**v) for k,v in config.items()}}
    out=args.output or root/'results/filter_study'/args.split
    if out.exists(): raise FileExistsError('Preserve existing study; choose a new experiment root to rerun')
    assets=scene_assets(root);verify_scene_assets(assets)
    predictor=Predictor(assets['checkpoint'])
    mapping=predictor.mapping
    if args.scene:
        from wildtrack.classification.detection import AnimalDetector, ScenePredictor
        predictor=ScenePredictor(predictor,AnimalDetector(assets['detector'],str(predictor.device)))
    path=args.manifest or root/'data/openimages_context_20261126/manifest.json'
    if path.suffix.lower()=='.json':
        manifest=pd.DataFrame(json.loads(path.read_text(encoding='utf-8')))
        manifest['relative_path']=manifest['tight_path']
        manifest['class_name']=manifest['class_slug']
        if args.scene:raise ValueError('Use a full-scene labeled CSV for --scene; tight crops do not evaluate localization')
    else:
        manifest=pd.read_csv(path,dtype={'id':str},keep_default_na=False)
    base=(args.image_root or path.parent).resolve()
    manifest['class_index']=manifest.class_name.map(mapping)
    if manifest.class_index.isna().any():raise ValueError('Manifest labels do not match the selected model')
    selected=manifest[manifest.split==args.split]
    if selected.empty: raise ValueError('No finalized data for the requested split')
    if selected.id.duplicated().any():raise ValueError('Duplicate image IDs in study')
    rows=[]
    for item in selected.itertuples():
        image_path=(base/item.relative_path).resolve()
        if not image_path.is_relative_to(base):raise ValueError('Image outside image root')
        with Image.open(image_path) as im: original=np.asarray(im.convert('RGB'))
        for name,setting in filters.items():
            start=time.perf_counter();image=apply_filters(original,setting);filter_ms=(time.perf_counter()-start)*1000
            prediction=predictor.predict(image)
            accepted=prediction.get('status','classified')=='classified'
            predicted=prediction['class_id'] if accepted and prediction['class_id'] is not None else -1
            rows.append(dict(id=item.id,true=int(item.class_index),condition=name,predicted=predicted,
                             status=prediction.get('status','classified'),confidence=prediction['confidence'],filter_ms=filter_ms,inference_ms=prediction['inference_ms']))
    table=pd.DataFrame(rows);baseline=table[table.condition=='original'].set_index('id').predicted
    summary=[]
    for name,group in table.groupby('condition'):
        labels=sorted(selected.class_index.astype(int).unique().tolist())
        summary.append(dict(condition=name,images=len(group),accuracy=accuracy_score(group.true,group.predicted),macro_f1=f1_score(group.true,group.predicted,labels=labels,average='macro',zero_division=0),prediction_flip_rate=float((group.set_index('id').predicted!=baseline).mean()),filter_ms_mean=group.filter_ms.mean(),inference_ms_mean=group.inference_ms.mean()))
    out.mkdir(parents=True)
    table.to_csv(out/'predictions.csv',index=False);pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    audit=dict(split=args.split,scope='full_scene_pipeline' if args.scene else 'known_tight_crop_classifier',
               model_version=assets['version'],checkpoint_sha256=assets['checkpoint_sha256'],
               manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               labels_in_macro_f1=labels,filters='Lab01 color formulas; OpenCV geometry/smoothing',
               limits='Validation reused; this is not independent test accuracy. No-detection and uncertain scene predictions count as failures. Detector is rerun on each filtered scene.')
    (out/'method.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__': main()
