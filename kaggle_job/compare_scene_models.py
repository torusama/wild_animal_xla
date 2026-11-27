"""Paired exploratory comparison on a fixed reviewed validation sample, never test."""
import collections
import csv
import json
from pathlib import Path
import random
import argparse

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score
import torch
from wildtrack.classification.model import Predictor
from wildtrack.classification.detection import AnimalDetector, ScenePredictor
from evaluate_scene_pilot import iou

ROOT=Path(__file__).resolve().parents[1]


# So sánh các model trên cùng ảnh toàn cảnh.
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    output=args.output or ROOT/'results/scene_model_comparison_20261126';output.mkdir(parents=True,exist_ok=True)
    checkpoints={'baseline':ROOT/'data/kaggle_context_20261126/baseline.pt',
                 'frozen_bn':ROOT/'results/kaggle_frozen_bn_download_20261126/context-frozen-bn/best.pt'}
    if args.candidate:
        checkpoints={'baseline':checkpoints['baseline'],'candidate':args.candidate}
    models={k:Predictor(p,device='cpu') for k,p in checkpoints.items()}
    detector=AnimalDetector(ROOT/'models/detection/MDV6-yolov10-c.pt')
    rows=json.loads((ROOT/'data/openimages_context_20261126/manifest.json').read_text())
    with (ROOT/'data/openimages_18_candidate_normalized_20261126/inventory.csv').open(newline='',encoding='utf-8') as f:
        inv={(r['ImageID'],r['class_name'].lower()):r for r in csv.DictReader(f)}
    randomizer=random.Random(20261126);selected=[]
    for cls in models['baseline'].classes:
        selected.extend(randomizer.sample([r for r in rows if r['split']=='val' and r['class_slug']==cls],2))
    records=[]
    for i,r in enumerate(selected):
        source=ROOT/'data/openimages_18_animals_v7'/inv[r['id'],r['class_slug']]['image_path']
        with Image.open(source) as im:
            im=im.convert('RGB');im.thumbnail((1280,1280),Image.Resampling.LANCZOS);image=np.array(im)
        truth=[r['box'][0]*im.width,r['box'][1]*im.height,r['box'][2]*im.width,r['box'][3]*im.height]
        proposals=detector.detect(image)
        entry=dict(id=r['id'],truth=r['class_slug'],box_area_fraction=r['area_fraction'],proposals=len(proposals))
        for name,model in models.items():
            full=model.predict(image)
            result=ScenePredictor(model,detector).predict_with_proposals(image,proposals)
            best=max(result['detections'],key=lambda d:iou(d['box'],truth),default=None)
            overlap=iou(best['box'],truth) if best else 0.
            entry[name]=dict(full_class=full['class_name'],full_confidence=full['confidence'],
                             scene_class=result['class_name'],scene_status=result['status'],
                             matched_iou=overlap,matched_class=best['class_name'] if best and overlap>=.5 else None,
                             matched_confidence=best['confidence'] if best and overlap>=.5 else None)
        records.append(entry)
        print(f"{i+1}/{len(selected)} {r['class_slug']} "+str({n:entry[n]['scene_class'] for n in models}),flush=True)
    summary={'n':len(records),'method':'same fixed 36 Open Images validation scenes, 2 per class, shared detector boxes; one supplied GT box per image',
             'limitation':'Exploratory reused AI-reviewed validation, not independent test or annotated livestream; source images may contain multiple animals and incomplete labels.', 'models':{}}
    for name in models:
        summary['models'][name]=dict(full_frame_correct=sum(r[name]['full_class']==r['truth'] for r in records),
            image_summary_matches_target=sum(r[name]['scene_class']==r['truth'] for r in records),
            gt_box_detected=sum(r[name]['matched_iou']>=.5 for r in records),
            gt_box_species_correct=sum(r[name]['matched_class']==r['truth'] for r in records),
            no_or_uncertain=sum(r[name]['scene_status']!='classified' for r in records))
    (output/'results.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
