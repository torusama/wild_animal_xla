"""Train a 19-output species/unknown head on frozen ImageNet ConvNeXt features."""
import copy
import argparse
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
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from torchvision import transforms

INPUT=Path('/kaggle/input')
OUT=Path('/kaggle/working/convnext-open-pilot')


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


# Học đầu phân lớp ConvNeXt và chọn ngưỡng Unknown.
def main():
    global INPUT, OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root',type=Path,default=INPUT)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args();INPUT=args.input_root;OUT=args.output
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    if not torch.cuda.is_available():raise RuntimeError('Kaggle GPU required')
    source=locate('manifest.json',['baseline.pt','classes.json','tight'])
    original=json.loads(source.read_text());mapping=json.loads((source.parent/'classes.json').read_text())['class_to_idx']
    if len(mapping)!=18 or set(r['split'] for r in original)!={'train','val'}:raise ValueError('Invalid target data')
    extra=locate('detector_overlay.json',['all_decisions.json']);overlay=json.loads(extra.read_text());decisions=json.loads((extra.parent/'all_decisions.json').read_text())
    excluded={(r['id'],r['class_slug']) for r in decisions if r.get('exclude_source_from_train')}
    unknown_path=locate('unknown_manifest.json',[]);unknown=json.loads(unknown_path.read_text())
    diverse_path=locate('diverse_unknown_manifest.json',[]);diverse=json.loads(diverse_path.read_text())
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
        if r['split']=='train':
            context_path=validate(source.parent/r['context_path'],r['context_sha256'],source.parent,r['raw_sha256'],r['split'])
            items['train'].append((context_path,mapping[r['class_slug']],0))
    for r in overlay:
        b=by_id[r['id'],r['class_slug']]
        if r['decision']!='accept' or r['source_raw_sha256']!=b['raw_sha256'] or r['split']!=b['split']:raise ValueError('Detector source review mismatch')
        path=validate(extra.parent/r['path'],r['sha256'],extra.parent,r['source_raw_sha256'],r['split'])
        items[r['split']].append((path,mapping[r['class_slug']],1))
    for r in unknown:
        if r['decision']!='accept' or not r.get('reviewer') or r['split'] not in items:raise ValueError('Unknown review invalid or diagnostic leakage')
        path=validate(unknown_path.parent/r['path'],r['sha256'],unknown_path.parent,r['raw_sha256'],r['split'])
        items[r['split']].append((path,18,2 if r['source_kind']=='outside' else 3))
    for r in diverse:
        if r['decision']!='accept' or not r.get('reviewer') or r['split'] not in items:raise ValueError('Invalid diverse negative review')
        path=validate(diverse_path.parent/r['path'],r['sha256'],diverse_path.parent,r['raw_sha256'],r['split'])
        items[r['split']].append((path,18,2))
    saved=torch.load(source.parent/'baseline.pt',map_location='cpu',weights_only=True)
    if saved['class_to_idx']!=mapping:raise ValueError('Target mapping mismatch')
    m=convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT).cuda().eval()
    m.classifier[2]=nn.Identity()
    for p in m.parameters():p.requires_grad_(False)
    # Trích đặc trưng và nhãn cho split được chọn.
    def extract(split):
        features=[];labels=[];kinds=[]
        with torch.no_grad():
            for x,y,k in DataLoader(Crops(items[split]),batch_size=64,shuffle=False):
                z=m(x.cuda());features.append(z);labels.append(y.cuda());kinds.append(k.cuda())
        return torch.cat(features),torch.cat(labels),torch.cat(kinds)
    tx,ty,tk=extract('train');vx,vy,vk=extract('val')
    train_x=tx;val_x=vx
    # Metric kinds: 0 tight known, 1 actual detector known, 2 outside target taxa, 3 background.
    baseline={'0':.93117440119408,'1':.39629629629629626}
    baseline_sha=hashlib.sha256((source.parent/'baseline.pt').read_bytes()).hexdigest()
    best=None;history=[]
    for seed in (42,43):
        torch.manual_seed(seed)
        head=nn.Linear(768,19).cuda()
        optimizer=torch.optim.AdamW(head.parameters(),lr=.005,weight_decay=.01)
        weight=torch.zeros_like(ty,dtype=torch.float)
        for kinds,total_weight in [((0,1),.8),((2,),.12),((3,),.08)]:
            mask=torch.zeros_like(ty,dtype=torch.bool)
            for k in kinds:mask|=tk==k
            if not mask.any():raise ValueError('Missing training group')
            weight[mask]=total_weight/mask.sum()
        for epoch in range(1,601):
            head.train();optimizer.zero_grad();loss=(nn.functional.cross_entropy(head(train_x),ty,reduction='none')*weight).sum();loss.backward();optimizer.step()
            if epoch%10:continue
            head.eval()
            with torch.no_grad():
                logits=head(val_x);known_pred=logits[:,:18].argmax(1);margin=logits[:,18]-logits[:,:18].max(1).values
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
            history.append(best_epoch or dict(seed=seed,epoch=epoch,eligible=False,best_tight_f1=float(f1s[0].max())))
            if best_epoch:
                if best is None or best_epoch['score']>best['metrics']['score']:
                    best={'metrics':best_epoch,'head':copy.deepcopy({k:v.detach().cpu() for k,v in head.state_dict().items()})}
            if epoch%50==0:print('SEED',seed,'epoch',epoch,'best',best['metrics'] if best else None,flush=True)
    OUT.mkdir()
    (OUT/'history.json').write_text(json.dumps(history,indent=2))
    if best is None:raise RuntimeError('No calibrated head preserves target-class quality; history saved')
    config=dict(baseline=baseline,baseline_sha256=baseline_sha,selected=best['metrics'],test_used=False,method='Frozen ImageNet ConvNeXt Tiny; 19-output linear probe; tight/context/detector training views; diverse unknown categories; validation unknown-logit bias calibration',feature_source='https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.convnext_tiny.html',limits='AI-reviewed limited negatives; reused validation for selecting head/threshold; diagnostic source IDs excluded. Requires post-training scene evaluation.')
    # Export the ImageNet backbone and learned 19-class head, including validation bias.
    m=m.cpu();m.classifier[2]=nn.Linear(768,19);m.classifier[2].load_state_dict(best['head'])
    with torch.no_grad():m.classifier[2].bias[18]-=best['metrics']['bias']
    artifact=dict(architecture='convnext_tiny',transform='letterbox224-imagenet-v1',class_to_idx=dict(mapping,unknown=18),model=m.state_dict(),config=config)
    torch.save(artifact,OUT/'best.pt')
    (OUT/'training_config.json').write_text(json.dumps(config,indent=2));(OUT/'history.json').write_text(json.dumps(history,indent=2));print('COMPLETE',json.dumps(config),flush=True)


if __name__=='__main__':main()
