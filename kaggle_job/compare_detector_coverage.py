"""Compare unchanged public detectors on the same 72 known validation source boxes."""
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from wildtrack.classification.detection import AnimalDetector

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/detector_coverage_comparison_20261126'


# Tính độ chồng lấp giữa hai bounding box.
def overlap(a,b):
    area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    aa=(a[2]-a[0])*(a[3]-a[1]);bb=(b[2]-b[0])*(b[3]-b[1])
    return area/(aa+bb-area) if aa+bb>area else 0.,area/aa if aa else 0.


# So sánh khả năng phủ đối tượng của các detector.
def main():
    torch.set_num_threads(4);OUT.mkdir(exist_ok=True)
    source=json.loads((ROOT/'data/openimages_context_20261126/manifest.json').read_text());by_key={(r['id'],r['class_slug']):r for r in source}
    candidates=[r for r in json.loads((ROOT/'data/detector_crop_review_20261126/candidates.json').read_text()) if r['split']=='val']
    with (ROOT/'data/openimages_18_candidate_normalized_20261126/inventory.csv').open(encoding='utf-8',newline='') as f:inv={(r['ImageID'],r['class_name'].lower()):r for r in csv.DictReader(f)}
    file=OUT/'predictions.json';records=json.loads(file.read_text()) if file.exists() else [];seen={(r['variant'],r['id'],r['class_slug']) for r in records}
    for variant in ('c','e-1280'):
        model=AnimalDetector(ROOT/f'models/detection/MDV6-yolov10-{variant}.pt')
        for i,r in enumerate(candidates):
            key=(r['id'],r['class_slug']);base=by_key[key]
            if (variant,*key) in seen:continue
            p=ROOT/'data/openimages_18_animals_v7'/inv[key]['image_path']
            if hashlib.sha256(p.read_bytes()).hexdigest()!=base['raw_sha256']:raise ValueError('Changed source')
            with Image.open(p) as im:im=im.convert('RGB');im.thumbnail((1280,1280),Image.Resampling.LANCZOS);image=np.array(im)
            box=base['box'];gt=[box[0]*im.width,box[1]*im.height,box[2]*im.width,box[3]*im.height]
            start=time.perf_counter();proposals=model.detect(image);elapsed=(time.perf_counter()-start)*1000
            best=max(proposals,key=lambda p:overlap(gt,p['box'])[0],default=None)
            iou,coverage=overlap(gt,best['box']) if best else (0.,0.)
            records.append(dict(variant=variant,id=r['id'],class_slug=r['class_slug'],iou=iou,coverage=coverage,matched=iou>=.5 and coverage>=.7,elapsed_ms=elapsed,proposals=proposals))
            file.write_text(json.dumps(records,indent=2))
            if (i+1)%12==0:print(variant,i+1,'/',len(candidates),flush=True)
    report=dict(limits='72 reused known validation sources; selected source target boxes only. Matching uses IoU>=0.5 and target coverage>=0.7. Missing geometry is counted as failure; precision cannot be measured because annotations are incomplete for other animals. CPU timings may include concurrent evaluation load.',variants={})
    for variant in ('c','e-1280'):
        group=[r for r in records if r['variant']==variant]
        report['variants'][variant]=dict(n=len(group),matched=sum(r['matched'] for r in group),by_class={cls:dict(n=sum(r['class_slug']==cls for r in group),matched=sum(r['class_slug']==cls and r['matched'] for r in group)) for cls in sorted({r['class_slug'] for r in group})},median_ms=float(np.median([r['elapsed_ms'] for r in group])))
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
