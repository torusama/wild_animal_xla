"""Package only visually reviewed unknown crops, with source and duplicate audits."""
import collections
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/diverse_unknown_review_20261126'
OUT=ROOT/'data/kaggle_diverse_unknown_20261126'
REJECT={6:'Spotted big cat: overlaps target taxonomy; cannot safely label Unknown',
        81:'Severely blurred',86:'Illustration',109:'Eye-only fragment',116:'Cooked food',
        120:'Illustration',127:'Wild caprine taxonomy ambiguous',134:'Wild caprine taxonomy ambiguous',
        136:'Small indistinct fragment',137:'Wild caprine taxonomy ambiguous',138:'Wild caprine taxonomy ambiguous',
        143:'Wild caprine taxonomy ambiguous',144:'Body fragment',152:'Body fragment',
        166:'Lemur: overlaps broad monkey target',168:'Lemur: overlaps broad monkey target',
        173:'Lemur: overlaps broad monkey target',196:'Small indistinct fragment',202:'Depiction',223:'Body fragment'}


# Tạo hash cảm nhận để tìm ảnh gần trùng nhau.
def dhash(path):
    with Image.open(path) as im:a=np.asarray(im.convert('L').resize((9,8)))
    return int.from_bytes(np.packbits(a[:,1:]>a[:,:-1]).tobytes(),'big')


# Đóng gói các mẫu Unknown bổ sung đã review.
def main():
    OUT.mkdir(exist_ok=True);dataset=OUT/'dataset';dataset.mkdir(exist_ok=True)
    order=json.loads((SOURCE/'review_order.json').read_text())
    records=json.loads((SOURCE/'candidates.json').read_text())
    # Conservatively omit any new sample close to an existing source/view.
    references=[]
    context=ROOT/'data/openimages_context_20261126'
    for r in json.loads((context/'manifest.json').read_text()):
        references.append((r['id'],r['raw_sha256'],dhash(context/r['tight_path'])))
    for r in json.loads((ROOT/'data/outside_species_review_20261126/candidates.json').read_text()):
        if 'path' in r:references.append((r['id'],r['raw_sha256'],dhash(ROOT/'data/outside_species_review_20261126'/r['path'])))
    for r in json.loads((ROOT/'data/kaggle_open_set_20261126/unknown_manifest.json').read_text()):
        if r['source_kind']=='background':
            p=ROOT/'data/background_review_20261126/images'/r['split']/(r['id']+'.jpg')
            references.append((r['id'],r['raw_sha256'],dhash(p)))
    accepted=[];seen=set();seen_hash=set();hashes=[]
    # Train first. Validation duplicates are rejected rather than moved between splits.
    records.sort(key=lambda r:(r['split']!='train',r['id']))
    for r in records:
        if r['decision']=='reject':continue
        index=order.index(r['id']);r['review_index']=index;r['reviewer']='AI visual review of contact sheets, 2026-11-26'
        if index in REJECT:
            r.update(decision='reject',reason=REJECT[index]);continue
        path=SOURCE/r['path']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r['sha256']:
            r.update(decision='reject',reason='Conflicting source annotations overwrote crop; hash mismatch');continue
        h=dhash(path)
        if r['id'] in seen or r['raw_sha256'] in seen_hash:
            r.update(decision='reject',reason='Duplicate source within new sample');continue
        if any(r['id']==i or r['raw_sha256']==raw or (h^other).bit_count()<=2 for i,raw,other in references):
            r.update(decision='reject',reason='Existing project/diagnostic source or near-duplicate view');continue
        if any((h^other).bit_count()<=2 for other in hashes):
            r.update(decision='reject',reason='Near-duplicate within new sample');continue
        seen.add(r['id']);seen_hash.add(r['raw_sha256']);hashes.append(h)
        r.update(decision='accept',reason='Visible real animal outside target classes; source taxon not relied on as exact species',source_kind='outside')
        accepted.append(r)
    (SOURCE/'review_decisions.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    manifest=[]
    with zipfile.ZipFile(dataset/'diverse_unknown.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for r in accepted:
            data=(SOURCE/r['path']).read_bytes()
            if hashlib.sha256(data).hexdigest()!=r['sha256']:raise ValueError('Reviewed crop changed')
            rel='diverse_unknown_images/'+r['split']+'/'+r['id']+'.jpg'
            archive.writestr(rel,data);manifest.append(dict(r,path=rel))
        archive.writestr('diverse_unknown_manifest.json',json.dumps(manifest,indent=2))
    (OUT/'diverse_unknown_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    summary=dict(accepted=dict(collections.Counter(r['split'] for r in accepted)),rejected=len(records)-len(accepted),
                 limits='AI review; source taxon labels often broad or noisy; reviewed as outside target taxonomy only. Exact ID/raw hashes and dHash distance<=2 excluded against existing known, unknown and diagnostic sources. Not proof against all near duplicates.')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    metadata=dict(title='Wildtrack Reviewed Diverse Unknown 20261126',id='vtan2405/wildtrack-diverse-unknown-20261126',licenses=[dict(name='other')])
    (dataset/'dataset-metadata.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
