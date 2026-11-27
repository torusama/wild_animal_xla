"""Small fixed validation sample: localization and species end-to-end, never test."""
import collections
import csv
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw
import torch
from wildtrack.classification.model import Predictor
from wildtrack.classification.detection import AnimalDetector, ScenePredictor, annotate_detections

ROOT=Path(__file__).resolve().parents[1]


# Tính tỉ lệ giao trên hợp của hai bounding box.
def iou(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union else 0.


# Đánh giá pipeline detector và classifier trên cảnh mẫu.
def main():
    torch.set_num_threads(4)
    out=ROOT/'results/scene_pipeline_20261126';out.mkdir(exist_ok=True)
    p=Predictor(ROOT/'results/kaggle_wild_animals_18_20261126/wild-animals-18/models/best.pt',device='cpu')
    scene=ScenePredictor(p,AnimalDetector(ROOT/'models/detection/MDV6-yolov10-c.pt'))
    manifest=json.loads((ROOT/'data/openimages_context_20261126/manifest.json').read_text())
    with (ROOT/'data/openimages_18_candidate_normalized_20261126/inventory.csv').open(newline='',encoding='utf-8') as f:
        inv={(r['ImageID'],r['class_name'].lower()):r for r in csv.DictReader(f)}
    rng=random.Random(20261126); selected=[]
    for cls in p.classes:
        selected.extend(rng.sample([r for r in manifest if r['split']=='val' and r['class_slug']==cls],2))
    rows=[];sheet=Image.new('RGB',(4*400,9*270),'white');draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(selected):
        source=ROOT/'data/openimages_18_animals_v7'/inv[r['id'],r['class_slug']]['image_path']
        with Image.open(source) as im:
            im=im.convert('RGB');im.thumbnail((1280,1280),Image.Resampling.LANCZOS)
            image=np.array(im)
        gt=[r['box'][0]*im.width,r['box'][1]*im.height,r['box'][2]*im.width,r['box'][3]*im.height]
        full=p.predict(image); result=scene.predict(image)
        match=max(result['detections'],key=lambda d:iou(d['box'],gt),default=None)
        overlap=iou(match['box'],gt) if match else 0.
        row=dict(id=r['id'],truth=r['class_slug'],full_frame=full['class_name'],
                 detected=overlap>=.5,matched_iou=overlap,
                 matched_species=match['class_name'] if match and overlap>=.5 else None,
                 matched_status=match['status'] if match and overlap>=.5 else 'missed',
                 top_summary=result['class_name'],detections=len(result['detections']),inference_ms=result['inference_ms'])
        rows.append(row);print(row,flush=True)
        panel=Image.fromarray(annotate_detections(image,result));pd=ImageDraw.Draw(panel);pd.rectangle(gt,outline='cyan',width=3)
        panel.thumbnail((400,235));x,y=(i%4)*400,(i//4)*270
        sheet.paste(panel,(x,y));draw.text((x+4,y+237),f"{r['class_slug']} | full: {full['class_name']}",fill='black')
        draw.text((x+4,y+252),f"ROI: {row['matched_species'] or 'missed'}",fill='black')
    sheet.save(out/'validation_scene_sheet.jpg')
    (out/'paired_results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    summary=dict(n=len(rows),full_frame_correct=sum(r['full_frame']==r['truth'] for r in rows),
                 localized_iou_05=sum(r['detected'] for r in rows),
                 localized_and_classified_correct=sum(r['detected'] and r['matched_species']==r['truth'] and r['matched_status']=='classified' for r in rows),
                 note='Fixed 2/source-class validation images. Cyan is source ground truth; green/orange are detector crops. Not independent livestream performance. Other animals may be present and are not fully annotated.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
    for name,image in [('gray',np.full((360,640,3),128,dtype=np.uint8)),('saved_live',np.array(Image.open(ROOT/'results/live_model_audit_20261126/live_1.jpg')))]:
        result=scene.predict(image);(out/(name+'.json')).write_text(json.dumps(result,indent=2));print(name,result['status'],result['class_name'],flush=True)


if __name__=='__main__':main()
