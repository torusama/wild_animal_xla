"""Experimental background rejection head; no unknown-animal claims and no test data."""
import copy
import hashlib
import json
import random
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18
from torchvision import transforms

INPUT=Path('/kaggle/input')
OUT=Path('/kaggle/working/background-gate')


# Tìm duy nhất nguồn dữ liệu có đủ file cần thiết.
def locate(name, required):
    candidates=[p.parent for p in INPUT.rglob(name) if all((p.parent/n).exists() for n in required)]
    if len(candidates)!=1:raise RuntimeError(f'Expected exactly one {name} dataset, found {len(candidates)}')
    return candidates[0]


class Crops(Dataset):
    # Khởi tạo dữ liệu và cấu hình cho đối tượng.
    def __init__(self, items, training):self.items=items;self.training=training
    # Trả số mẫu của dataset.
    def __len__(self):return len(self.items)
    # Đọc một mẫu và trả tensor cùng nhãn tương ứng.
    def __getitem__(self,i):
        path,label=self.items[i]
        with Image.open(path) as im:
            im=ImageOps.pad(im.convert('RGB'),(224,224),method=Image.Resampling.BILINEAR,color=(0,0,0))
            if self.training:im=transforms.RandomHorizontalFlip()(im)
            t=transforms.functional.normalize(transforms.functional.to_tensor(im),[.485,.456,.406],[.229,.224,.225])
        return t,label


# Huấn luyện bộ từ chối ảnh nền từ đặc trưng cố định.
def main():
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('Kaggle GPU required')
    context=locate('manifest.json',['classes.json','baseline.pt','tight','context'])
    bg=locate('background_manifest.json',['background'])
    rows=json.loads((context/'manifest.json').read_text());neg=json.loads((bg/'background_manifest.json').read_text())
    if set(r['split'] for r in rows)!={'train','val'} or set(r['split'] for r in neg)!={'train','val'}:raise ValueError('Only train and validation allowed')
    for r in neg:
        p=(bg/r['path']).resolve()
        if not p.is_relative_to(bg.resolve()) or r['decision']!='accept' or hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Invalid background review or hash')
    if {r['source_raw_sha256'] for r in neg if r['split']=='train'} & {r['raw_sha256'] for r in rows if r['split']=='val'}:raise ValueError('Train background overlaps validation source')
    if {r['source_raw_sha256'] for r in neg if r['split']=='val'} & {r['raw_sha256'] for r in rows if r['split']=='train'}:raise ValueError('Validation background overlaps train source')
    for r in rows:
        p=(context/r['tight_path']).resolve()
        if not p.is_relative_to(context.resolve()) or hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Invalid positive crop')
    saved=torch.load(context/'baseline.pt',map_location='cpu',weights_only=True)
    model=resnet18(weights=None);model.fc=nn.Linear(512,18);model.load_state_dict(saved['model']);model.fc=nn.Identity();model=model.cuda().eval()
    for p in model.parameters():p.requires_grad_(False)
    # Trích đặc trưng từ backbone cho các ảnh đầu vào.
    def features(split):
        items=[(context/r['tight_path'],1) for r in rows if r['split']==split]+[(bg/r['path'],0) for r in neg if r['split']==split]
        loader=DataLoader(Crops(items,False),batch_size=64,shuffle=False,num_workers=0)
        x=[];y=[]
        with torch.inference_mode():
            for images,labels in loader:x.append(model(images.cuda()).cpu());y.append(labels)
        return torch.cat(x),torch.cat(y).float()
    x,y=features('train');vx,vy=features('val');x=x.cuda();y=y.cuda();vx=vx.cuda();vy=vy.cuda()
    head=nn.Linear(512,1).cuda();opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
    # Each source image appears once; balance loss rather than inflating negative sample count.
    weight=torch.where(y==1,.5/(y==1).sum(),.5/(y==0).sum())*len(y)
    lossfn=nn.BCEWithLogitsLoss(reduction='none');best=None;best_bal=-1
    for epoch in range(1,51):
        head.train();opt.zero_grad();loss=(lossfn(head(x).squeeze(1),y)*weight).mean();loss.backward();opt.step()
        head.eval()
        with torch.no_grad():
            prob=head(vx).squeeze(1).sigmoid();positive=prob[vy==1];negative=prob[vy==0]
            # Select threshold on validation only, retaining at least 95% of known animal crops.
            threshold=float(torch.quantile(positive,.05));recall=float((positive>=threshold).float().mean());rejection=float((negative<threshold).float().mean());score=(recall+rejection)/2
        if score>best_bal:
            best_bal=score;best=dict(epoch=epoch,threshold=threshold,animal_recall=recall,background_rejection=rejection,head=copy.deepcopy({k:v.cpu() for k,v in head.state_dict().items()}))
        if epoch%10==0:print('epoch',epoch,'val animal recall',round(recall,4),'background rejection',round(rejection,4),flush=True)
    OUT.mkdir()
    metrics={k:v for k,v in best.items() if k!='head'}
    metrics.update(train_positive=int((y==1).sum()),train_background=int((y==0).sum()),val_positive=int((vy==1).sum()),val_background=int((vy==0).sum()),test_evaluated=False,
                   limitations='Background-only negatives, AI-reviewed, not unseen animal species. Not evaluated on live camera traps; thresholds tuned on same validation; cannot prove open-set recognition.',baseline_sha256=hashlib.sha256((context/'baseline.pt').read_bytes()).hexdigest())
    torch.save({'head':best['head'],'threshold':best['threshold'],'architecture':'resnet18-frozen-binary-head','metadata':metrics},OUT/'background_gate.pt')
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print('COMPLETE',json.dumps(metrics),flush=True)


if __name__=='__main__':main()
