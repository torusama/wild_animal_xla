"""Freeze a small unused-source crop audit before inspecting candidate predictions."""
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/fresh_known_audit_20261126'


# Tạo hash cảm nhận để tìm ảnh gần trùng nhau.
def dhash(path):
    with Image.open(path) as im:a=np.asarray(im.convert('L').resize((9,8)))
    return int.from_bytes(np.packbits(a[:,1:]>a[:,:-1]).tobytes(),'big')


# Chọn mẫu known mới để kiểm tra ngoài thí nghiệm chính.
def main():
    OUT.mkdir(exist_ok=True)
    with (ROOT/'results/dataset/openimages_review_20261126/review_decisions.csv').open(encoding='utf-8',newline='') as f:
        seen={r['ImageID'] for r in csv.DictReader(f)}
    old=json.loads((ROOT/'data/openimages_context_20261126/manifest.json').read_text())
    raw={r['raw_sha256'] for r in old}
    hashes=[dhash(ROOT/'data/openimages_context_20261126'/r['tight_path']) for r in old]
    with (ROOT/'data/openimages_18_candidate_normalized_20261126/inventory.csv').open(encoding='utf-8',newline='') as f:inv=list(csv.DictReader(f))
    rng=random.Random(20261128);records=[]
    for cls in sorted({r['class_name'] for r in inv}):
        pool=[r for r in inv if r['class_name']==cls and r['ImageID'] not in seen and r['sha256'] not in raw and r['status']=='candidate' and r['split']!='test']
        rng.shuffle(pool);count=0
        for r in pool:
            p=ROOT/'data/openimages_18_candidate_normalized_20261126'/r['normalized_path'];h=dhash(p)
            if any((h^other).bit_count()<=2 for other in hashes):continue
            records.append(dict(id=r['ImageID'],class_slug=cls.lower(),path=str(p.relative_to(ROOT)),
                                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),raw_sha256=r['sha256'],
                                source_url=r['image_url'],decision='pending',reviewer=''))
            seen.add(r['ImageID']);raw.add(r['sha256']);hashes.append(h);count+=1
            if count==4:break
    (OUT/'candidates.json').write_text(json.dumps(records,indent=2))
    for start in range(0,len(records),24):
        sheet=Image.new('RGB',(1320,820),'white');draw=ImageDraw.Draw(sheet)
        for i,r in enumerate(records[start:start+24]):
            with Image.open(ROOT/r['path']) as im:im.thumbnail((215,170));sheet.paste(im,((i%6)*220,(i//6)*205))
            draw.text(((i%6)*220+3,(i//6)*205+175),str(start+i)+' '+r['class_slug'],fill='black')
        sheet.save(OUT/f'review_{start//24}.jpg')
    print('Prepared unused-source audit:',len(records),flush=True)


if __name__=='__main__':main()
