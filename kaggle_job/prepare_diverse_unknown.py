"""Fetch a small attributable out-of-label sample for visual review; never use project test."""
import concurrent.futures
import csv
import hashlib
import io
import json
from pathlib import Path
import random

import requests
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/diverse_unknown_review_20261126'
# Bear and porcupine diagnostic sources are deliberately absent.
CLASSES={'/m/01yrx':'cat','/m/0bt9lr':'dog','/m/0306r':'fox','/m/09f20':'hippopotamus',
         '/m/03k3r':'horse','/m/01xq0k1':'cattle','/m/04c0y':'kangaroo','/m/09ddx':'duck',
         '/m/09d5_':'owl','/m/0gv1x':'parrot','/m/09b5t':'chicken','/m/03fwl':'goat',
         '/m/07bgp':'sheep','/m/068zj':'pig','/m/0dq75':'raccoon','/m/09ld4':'frog',
         '/m/0cydv':'caterpillar','/m/0120dh':'sea_turtle','/m/03fj2':'goldfish','/m/0d8zb':'jellyfish'}


# Chuẩn bị mẫu Unknown từ nhiều nhóm động vật khác.
def main():
    OUT.mkdir(exist_ok=True)
    groups={n:{} for n in CLASSES.values()}
    with (ROOT/'data/metadata/openimages_v5_validation_bbox.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            if r['LabelName'] in CLASSES and r.get('IsDepiction')=='0' and r.get('IsGroupOf')=='0':
                groups[CLASSES[r['LabelName']]].setdefault(r['ImageID'],r)
    with (ROOT/'data/openimages_18_candidate_normalized_20261126/inventory.csv').open(newline='') as f:
        known={r['ImageID'] for r in csv.DictReader(f)}
    previous=ROOT/'data/outside_species_review_20261126/candidates.json'
    if previous.exists():known.update(r['id'] for r in json.loads(previous.read_text()))
    rng=random.Random(20261126);selected=[]
    for cls,g in groups.items():
        pool=[v for k,v in sorted(g.items()) if k not in known];rng.shuffle(pool)
        for i,r in enumerate(pool[:12]):
            split='train' if i<8 else 'val'
            selected.append(dict(r,source_class=cls,split=split))
    ids={r['ImageID'] for r in selected};meta_path=OUT/'source_metadata.json'
    if not meta_path.exists() or not ids.issubset(json.loads(meta_path.read_text(encoding='utf-8'))):
        response=requests.get('https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv',stream=True,timeout=(20,90));response.raise_for_status()
        metadata={r['ImageID']:r for r in csv.DictReader((line.decode('utf-8') for line in response.iter_lines() if line)) if r['ImageID'] in ids}
        meta_path.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    metadata=json.loads(meta_path.read_text(encoding='utf-8'))
    if not ids.issubset(metadata):raise ValueError('Missing source attribution')
    # Tải ảnh nguồn và kiểm tra dữ liệu nhận được.
    def fetch(r):
        ident=r['ImageID'];meta=metadata[ident];record=dict(id=ident,source_class=r['source_class'],split=r['split'],decision='pending',
            author=meta['Author'],license=meta['License'],source_url=meta['OriginalLandingURL'],reviewer='')
        if float(meta.get('Rotation') or 0)!=0:return dict(record,decision='reject',reason='Nonzero source rotation')
        rawpath=OUT/'raw'/(ident+'.jpg');rawpath.parent.mkdir(exist_ok=True)
        if not rawpath.exists():
            response=requests.get(f'https://open-images-dataset.s3.amazonaws.com/validation/{ident}.jpg',timeout=(20,60));response.raise_for_status();rawpath.write_bytes(response.content)
        raw=rawpath.read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            im=im.convert('RGB');box=[float(r[k]) for k in ('XMin','YMin','XMax','YMax')]
            if not 0<=box[0]<box[2]<=1 or not 0<=box[1]<box[3]<=1:raise ValueError('Invalid source box')
            x1,y1,x2,y2=box;dx=(x2-x1)*.1;dy=(y2-y1)*.1
            bounds=(max(0,int((x1-dx)*im.width)),max(0,int((y1-dy)*im.height)),min(im.width,int((x2+dx)*im.width+.5)),min(im.height,int((y2+dy)*im.height+.5)))
            crop=im.crop(bounds)
            if min(crop.size)<32:return dict(record,decision='reject',reason='Small crop')
            crop.thumbnail((512,512));rel=Path('images')/r['split']/(ident+'.jpg');p=OUT/rel;p.parent.mkdir(parents=True,exist_ok=True);crop.save(p,quality=95)
        return dict(record,path=rel.as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),raw_sha256=hashlib.sha256(raw).hexdigest(),source_box=box)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(fetch,selected))
    (OUT/'candidates.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    review=[r for r in records if r['decision']=='pending']
    for start in range(0,len(review),24):
        sheet=Image.new('RGB',(6*220,4*205),'white');draw=ImageDraw.Draw(sheet)
        for i,r in enumerate(review[start:start+24]):
            with Image.open(OUT/r['path']) as im:im.thumbnail((215,170));sheet.paste(im,((i%6)*220,(i//6)*205))
            draw.text(((i%6)*220+3,(i//6)*205+175),str(start+i)+' '+r['source_class']+' '+r['split'],fill='black')
        sheet.save(OUT/f'review_{start//24}.jpg')
    (OUT/'review_order.json').write_text(json.dumps([r['id'] for r in review],indent=2))
    print('Downloaded',len(records),'pending',len(review),flush=True)


if __name__=='__main__':main()
