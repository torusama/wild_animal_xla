"""Learn an unknown gate on frozen baseline features; preserve target-class logits."""
import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18
from torchvision import transforms

INPUT=Path('/kaggle/input')
OUT=Path('/kaggle/working/frozen-open-gate')


# Tìm duy nhất nguồn dữ liệu có đủ file cần thiết.
def locate(name,required):
    paths=[p for p in INPUT.rglob(name) if all((p.parent/n).exists() for n in required)]
    if len(paths)!=1:raise ValueError(f'Expected one {name}; found {len(paths)}')
    return paths[0]


class Crops(Dataset):
    # Khởi tạo dữ liệu và cấu hình cho đối tượng.
    def __init__(self,items):self.items=items
    # Trả số mẫu của dataset.
    def __len__(self):return len(self.items)
    # Đọc một mẫu và trả tensor cùng nhãn tương ứng.
    def __getitem__(self,i):
        path,label,kind=self.items[i]
        with Image.open(path) as im:
            im=ImageOps.pad(im.convert('RGB'),(224,224),method=Image.Resampling.BILINEAR,color=(0,0,0))
            x=transforms.functional.normalize(transforms.functional.to_tensor(im),[.485,.456,.406],[.229,.224,.225])
        return x,label,kind


# Huấn luyện cổng Unknown trên đặc trưng backbone cố định.
def main():
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    if not torch.cuda.is_available():raise RuntimeError('Kaggle GPU required')
    source=locate('manifest.json',['baseline.pt','classes.json','tight'])
    original=json.loads(source.read_text());mapping=json.loads((source.parent/'classes.json').read_text())['class_to_idx']
    if len(mapping)!=18 or set(r['split'] for r in original)!={'train','val'}:raise ValueError('Invalid target data')
    extra=locate('detector_overlay.json',['all_decisions.json']);overlay=json.loads(extra.read_text());decisions=json.loads((extra.parent/'all_decisions.json').read_text())
    excluded={(r['id'],r['class_slug']) for r in decisions if r.get('exclude_source_from_train')}
    unknown_path=locate('unknown_manifest.json',[]);unknown=json.loads(unknown_path.read_text())
    by_id={(r['id'],r['class_slug']):r for r in original}
    items={'train':[],'val':[]}
    raw_splits={}
    # Kiểm tra dữ liệu và điều kiện đầu vào trước khi chạy.
    def validate(path,expected,root,raw,split):
        path=path.resolve()
        if not path.is_relative_to(root.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Image hash/path mismatch')
        if raw in raw_splits and raw_splits[raw]!=split:raise ValueError('Cross-split source hash')
        raw_splits[raw]=split
        return path
    for r in original:
        if (r['id'],r['class_slug']) in excluded:
            if r['split']!='train':raise ValueError('Cannot exclude target validation')
            continue
        path=validate(source.parent/r['tight_path'],r['sha256'],source.parent,r['raw_sha256'],r['split'])
        items[r['split']].append((path,mapping[r['class_slug']],0))
    for r in overlay:
        b=by_id[r['id'],r['class_slug']]
        if r['decision']!='accept' or r['source_raw_sha256']!=b['raw_sha256'] or r['split']!=b['split']:raise ValueError('Detector source review mismatch')
        path=validate(extra.parent/r['path'],r['sha256'],extra.parent,r['source_raw_sha256'],r['split'])
        items[r['split']].append((path,mapping[r['class_slug']],1))
    for r in unknown:
        if r['decision']!='accept' or not r.get('reviewer') or r['split'] not in items:raise ValueError('Unknown review invalid or diagnostic leakage')
        path=validate(unknown_path.parent/r['path'],r['sha256'],unknown_path.parent,r['raw_sha256'],r['split'])
        items[r['split']].append((path,18,2 if r['source_kind']=='outside' else 3))
    saved=torch.load(source.parent/'baseline.pt',map_location='cpu',weights_only=True)
    m=resnet18(weights=None);m.fc=nn.Linear(512,18);m.load_state_dict(saved['model']);m=m.cuda().eval()
    for p in m.parameters():p.requires_grad_(False)
    encoder=nn.Sequential(*list(m.children())[:-1])
    # Trích đặc trưng và nhãn cho split được chọn.
    def extract(split):
        features=[];labels=[];kinds=[];logits=[]
        with torch.no_grad():
            for x,y,k in DataLoader(Crops(items[split]),batch_size=64,shuffle=False):
                z=encoder(x.cuda()).flatten(1);features.append(z);labels.append(y.cuda());kinds.append(k.cuda());logits.append(m.fc(z))
        return torch.cat(features),torch.cat(labels),torch.cat(kinds),torch.cat(logits)
    tx,ty,tk,tl=extract('train');vx,vy,vk,vl=extract('val')
    mean=tx.mean(0);std=tx.std(0).clamp_min(.1)
    train_x=(tx-mean)/std;val_x=(vx-mean)/std
    # Metric kinds: 0 tight known, 1 actual detector known, 2 outside target taxa, 3 background.
    known_pred=vl.argmax(1);known_log_conf=vl.log_softmax(1).max(1).values
    baseline={}
    for k in (0,1):
        mask=vk==k;baseline[str(k)]=float(f1_score(vy[mask].cpu(),known_pred[mask].cpu(),labels=list(range(18)),average='macro',zero_division=0))
    baseline_sha=hashlib.sha256((source.parent/'baseline.pt').read_bytes()).hexdigest()
    best=None;history=[]
    for seed in (42,43,44):
        torch.manual_seed(seed)
        head=nn.Sequential(nn.Linear(512,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,1)).cuda()
        optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
        weight=torch.zeros_like(ty,dtype=torch.float)
        for kinds,total_weight in [((0,1),.5),((2,),.3),((3,),.2)]:
            mask=torch.zeros_like(ty,dtype=torch.bool)
            for k in kinds:mask|=tk==k
            if not mask.any():raise ValueError('Missing training group')
            weight[mask]=total_weight/mask.sum()
        target=(ty==18).float()
        for epoch in range(1,301):
            head.train();optimizer.zero_grad();loss=(nn.functional.binary_cross_entropy_with_logits(head(train_x).squeeze(1),target,reduction='none')*weight).sum();loss.backward();optimizer.step()
            if epoch%10:continue
            head.eval()
            with torch.no_grad():margin=head(val_x).squeeze(1)-known_log_conf
            # Calibrate gate bias to retain the known validation class quality.
            margins=margin.cpu().numpy();kinds=vk.cpu().numpy();truth=vy.cpu().numpy();kp=known_pred.cpu().numpy()
            thresholds=np.sort(margins[(kinds==0)|(kinds==1)])
            predicted=np.where(margins[None,:]>thresholds[:,None],18,kp[None,:])
            f1s={}
            for k in (0,1):
                mask=kinds==k;gt=truth[mask];pr=predicted[:,mask]
                pc=(pr[:,:,None]==np.arange(18)[None,None,:]).sum(axis=1)
                tp=((pr==gt[None,:])[:,:,None] & (gt[None,:,None]==np.arange(18)[None,None,:])).sum(axis=1)
                denom=pc+np.bincount(gt,minlength=19)[:18][None,:]
                f1s[k]=np.divide(2*tp,denom,out=np.zeros_like(tp,dtype=float),where=denom>0).mean(axis=1)
            rejection=(predicted[:,kinds==0]==18).mean(axis=1)
            outside=(predicted[:,kinds==2]==18).mean(axis=1);background=(predicted[:,kinds==3]==18).mean(axis=1)
            scores=(outside+background)/2
            eligible=(f1s[0]>=baseline['0']-.01)&(f1s[1]>=baseline['1']-.02)&(rejection<=.05)
            scores=np.where(eligible,scores,-1.)
            selected=int(scores.argmax());best_epoch=None
            if scores[selected]>=0:
                j=selected
                best_epoch=dict(seed=seed,epoch=epoch,bias=float(thresholds[j]),tight_macro_f1=float(f1s[0][j]),detector_macro_f1=float(f1s[1][j]),outside_recall=float(outside[j]),background_recall=float(background[j]),known_rejected=float(rejection[j]),score=float(scores[j]))
            if best_epoch:
                history.append(best_epoch)
                if best is None or best_epoch['score']>best['metrics']['score']:
                    best={'metrics':best_epoch,'head':copy.deepcopy({k:v.detach().cpu() for k,v in head.state_dict().items()})}
            if epoch%50==0:print('SEED',seed,'epoch',epoch,'best',best['metrics'] if best else None,flush=True)
    if best is None:raise RuntimeError('No calibrated head preserves target-class quality')
    OUT.mkdir()
    config=dict(baseline=baseline,baseline_sha256=baseline_sha,selected=best['metrics'],test_used=False,method='Frozen baseline feature extractor and 18-class logits; standardised 512 features; MLP 64; weighted BCE; validation bias calibration',limits='Small AI reviewed negatives; validation reused for selecting head/threshold; diagnostic taxa not supplied. Requires post-training external evaluation.')
    # Composite network uses exactly the preserved baseline classifier, plus a learned reject head.
    artifact={k:v for k,v in saved.items() if k not in ('optimizer',)}
    artifact.update(unknown_gate=dict(head=best['head'],mean=mean.cpu(),std=std.cpu(),bias=best['metrics']['bias'],hidden=64),config=config)
    torch.save(artifact,OUT/'best.pt')
    (OUT/'training_config.json').write_text(json.dumps(config,indent=2));(OUT/'history.json').write_text(json.dumps(history,indent=2));print('COMPLETE',json.dumps(config),flush=True)


if __name__=='__main__':main()
