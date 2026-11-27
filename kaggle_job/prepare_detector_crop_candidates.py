"""Generate actual detector-crop candidates from reviewed source IDs, never test."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw
import torch
from wildtrack.classification.detection import AnimalDetector, crop_bounds

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/detector_crop_review_20261126'


# Tính độ chồng lấp giữa hai bounding box.
def overlap(a,b):
    area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    aa=(a[2]-a[0])*(a[3]-a[1]);bb=(b[2]-b[0])*(b[3]-b[1])
    return area/(aa+bb-area) if aa+bb>area else 0.,area/aa if aa else 0.


# Tạo crop detector từ nguồn đã chọn để review.
def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    rows=json.loads((ROOT/'data/openimages_context_20261126/manifest.json').read_text())
    with (ROOT/'data/openimages_18_candidate_normalized_20261126/inventory.csv').open(encoding='utf-8',newline='') as f:
        inv={(r['ImageID'],r['class_name'].lower()):r for r in csv.DictReader(f)}
    used={r['id'] for r in json.loads((ROOT/'results/scene_model_comparison_20261126/results.json').read_text())}
    rng=random.Random(20261127);selected=[]
    for cls in sorted({r['class_slug'] for r in rows}):
        for split,quota in [('train',12),('val',4)]:
            pool=[r for r in rows if r['class_slug']==cls and r['split']==split and r['id'] not in used]
            selected.extend(rng.sample(pool,min(quota,len(pool))))
    manifest=OUT/'candidates.json'
    records=json.loads(manifest.read_text()) if manifest.exists() else []
    seen={(r['id'],r['class_slug']) for r in records}
    detector=AnimalDetector(ROOT/'models/detection/MDV6-yolov10-c.pt')
    for i,r in enumerate(selected):
        if (r['id'],r['class_slug']) in seen:continue
        src=ROOT/'data/openimages_18_animals_v7'/inv[r['id'],r['class_slug']]['image_path']
        content=src.read_bytes()
        if hashlib.sha256(content).hexdigest()!=r['raw_sha256']:raise ValueError('Changed source image')
        with Image.open(src) as im:
            im=im.convert('RGB');im.thumbnail((1280,1280),Image.Resampling.LANCZOS);image=np.array(im)
        gt=[r['box'][0]*im.width,r['box'][1]*im.height,r['box'][2]*im.width,r['box'][3]*im.height]
        proposals=detector.detect(image)
        best=max(proposals,key=lambda p:overlap(gt,p['box'])[0],default=None)
        iou,coverage=overlap(gt,best['box']) if best else (0.,0.)
        rec=dict(id=r['id'],class_slug=r['class_slug'],split=r['split'],source_raw_sha256=r['raw_sha256'],
                 source_url=r['source_url'],license=r['license'],author=r['author'],source_gt=gt,
                 detector_box=best['box'] if best else None,iou=iou,target_coverage=coverage,
                 decision='pending' if iou>=.5 and coverage>=.7 else 'reject_geometry',
                 reviewer='',path=None,sha256=None)
        if rec['decision']=='pending':
            bounds=crop_bounds(best['box'],im.width,im.height,padding=.1)
            crop=im.crop(bounds);crop.thumbnail((512,512),Image.Resampling.LANCZOS)
            rel=Path('images')/r['split']/r['class_slug']/(r['id']+'.jpg')
            p=OUT/rel;p.parent.mkdir(parents=True,exist_ok=True);crop.save(p,quality=95)
            rec.update(path=rel.as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        records.append(rec);manifest.write_text(json.dumps(records,indent=2),encoding='utf-8')
        if (i+1)%24==0:print('Processed',i+1,'/',len(selected),flush=True)
    pending=[r for r in records if r['decision']=='pending']
    for split in ('train','val'):
        group=[r for r in pending if r['split']==split]
        for start in range(0,len(group),24):
            sheet=Image.new('RGB',(6*220,4*205),'white');draw=ImageDraw.Draw(sheet)
            for i,r in enumerate(group[start:start+24]):
                with Image.open(OUT/r['path']) as im:
                    im.thumbnail((215,170));sheet.paste(im,((i%6)*220,(i//6)*205))
                draw.text(((i%6)*220+3,(i//6)*205+174),str(start+i)+' '+r['class_slug'],fill='black')
                draw.text(((i%6)*220+3,(i//6)*205+189),r['id'][:10],fill='black')
            sheet.save(OUT/f'{split}_{start//24}.jpg')
    (OUT/'review_order.json').write_text(json.dumps({s:[r['id'] for r in pending if r['split']==s] for s in ('train','val')},indent=2))
    print('DONE',collections.Counter((r['split'],r['decision']) for r in records),flush=True)


if __name__=='__main__':main()
