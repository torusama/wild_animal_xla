"""Recalibrate only Unknown bias on existing validation with stricter known coverage."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score
import torch
from torch.utils.data import DataLoader,Dataset

from wildtrack.classification.model import Predictor

ROOT=Path(__file__).resolve().parents[1]


class Items(Dataset):
    # Khởi tạo dữ liệu và cấu hình cho đối tượng.
    def __init__(self,rows,predictor):self.rows=rows;self.transform=predictor.transform
    # Trả số mẫu của dataset.
    def __len__(self):return len(self.rows)
    # Đọc một mẫu và trả tensor cùng nhãn tương ứng.
    def __getitem__(self,i):
        path,y,kind=self.rows[i]
        with Image.open(path) as im:x=self.transform(im.convert('RGB'))
        return x,y,kind


# Hiệu chỉnh bias Unknown trên validation đã có.
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('checkpoint',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    torch.set_num_threads(4);args.output.mkdir(parents=True,exist_ok=True)
    sha=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    p=Predictor(args.checkpoint,device='cpu');rows=[]
    for r in json.loads((ROOT/'data/openimages_context_20261126/manifest.json').read_text()):
        if r['split']=='val':rows.append((ROOT/'data/openimages_context_20261126'/r['tight_path'],p.mapping[r['class_slug']],0))
    for r in json.loads((ROOT/'data/detector_crop_review_20261126/review_decisions.json').read_text()):
        if r['split']=='val' and r['decision']=='accept':rows.append((ROOT/'data/detector_crop_review_20261126'/r['path'],p.mapping[r['class_slug']],1))
    for r in json.loads((ROOT/'data/kaggle_open_set_20261126/unknown_manifest.json').read_text()):
        if r['split']!='val':continue
        kind=r['source_kind'];base='outside_species_review_20261126' if kind=='outside' else 'background_review_20261126'
        rows.append((ROOT/'data'/base/'images/val'/(r['id']+'.jpg'),18,2 if kind=='outside' else 3))
    for r in json.loads((ROOT/'data/diverse_unknown_review_20261126/review_decisions.json').read_text()):
        if r['split']=='val' and r['decision']=='accept':rows.append((ROOT/'data/diverse_unknown_review_20261126'/r['path'],18,2))
    cache=args.output/'validation_logits.npz'
    if cache.exists():
        data=np.load(cache)
        if str(data['checkpoint_sha256'])!=sha:raise ValueError('Different checkpoint in cache')
        logits=data['logits'];truth=data['truth'];kinds=data['kinds']
    else:
        logs=[];ys=[];ks=[]
        with torch.inference_mode():
            for x,y,k in DataLoader(Items(rows,p),batch_size=32):logs.extend(p.model(x).tolist());ys.extend(y.tolist());ks.extend(k.tolist())
        logits=np.array(logs);truth=np.array(ys);kinds=np.array(ks)
        np.savez_compressed(cache,checkpoint_sha256=sha,logits=logits,truth=truth,kinds=kinds)
    known=logits[:,:18].argmax(1);margin=logits[:,18]-logits[:,:18].max(1)
    choices=[]
    for threshold in sorted(set(margin[(kinds==0)|(kinds==1)].tolist())):
        pred=np.where(margin>threshold,18,known)
        metrics=dict(delta=float(threshold),known_macro_f1=f1_score(truth[kinds==0],pred[kinds==0],labels=list(range(18)),average='macro',zero_division=0),
                     detector_macro_f1=f1_score(truth[kinds==1],pred[kinds==1],labels=list(range(18)),average='macro',zero_division=0),
                     known_rejected=float((pred[kinds==0]==18).mean()),outside_recall=float((pred[kinds==2]==18).mean()),background_recall=float((pred[kinds==3]==18).mean()))
        metrics['score']=(metrics['outside_recall']+metrics['background_recall'])/2
        if metrics['known_rejected']<=.01 and metrics['known_macro_f1']>=.93117440119408-.01 and metrics['detector_macro_f1']>=.39629629629629626-.02:choices.append(metrics)
    if not choices:raise RuntimeError('Cannot calibrate while preserving known coverage')
    best=max(choices,key=lambda r:(r['score'],r['known_macro_f1']))
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    saved['model']['classifier.2.bias'][18]-=best['delta']
    audit=dict(checkpoint_sha256=sha,selected=best,method='Unknown bias only; maximum 1% known validation rejection; threshold selected on original validation only. No fresh-known, diagnostic or external frames used.',limits='Validation reused. External acceptance remains required.')
    saved['config']['coverage_calibration']=audit
    torch.save(saved,args.output/'best.pt');(args.output/'calibration.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit),flush=True)


if __name__=='__main__':main()
