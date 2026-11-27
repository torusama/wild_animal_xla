"""Compare 224px baseline with 384px fine-tuning on the same weak-label pilot."""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

INPUT = Path('/kaggle/input')
OUTPUT = Path('/kaggle/working/wildtrack-resolution-pilot')
BASELINE_SHA = '4a346215f9920dd88755aa5fcaf5aca7b6196948a73a889d5eefa8e58f476ff0'
BASELINE_F1 = 0.7350705893752159
SEED = 42
EPOCHS = 12
PATIENCE = 5
BATCH_SIZE = 32


class Letterbox:
    # Lưu kích thước canvas chuẩn hóa đầu vào.
    def __init__(self, size): self.size = size
    # Áp dụng phép tiền xử lý đã cấu hình lên ảnh đầu vào.
    def __call__(self, image):
        return ImageOps.pad(image.convert('RGB'), (self.size, self.size), method=Image.Resampling.BILINEAR, color=(0, 0, 0))


# Tạo pipeline đưa ảnh về tensor chuẩn hóa.
def transform(size, training=False):
    steps = [Letterbox(size)]
    if training:
        steps += [transforms.RandomHorizontalFlip(), transforms.ColorJitter(brightness=0.15, contrast=0.15)]
    return transforms.Compose(steps + [transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])


# Tìm gói dữ liệu đầu vào của Kaggle.
def locate_input():
    roots=[]
    for file in INPUT.rglob('pilot_manifest.csv'):
        root=file.parents[2]
        if (root/'configs/classes.json').is_file() and (root/'data/processed').is_dir() and (root/'src/wildtrack/classification/model.py').is_file():
            roots.append(root)
    if len(roots)!=1: raise RuntimeError(f'Expected one pilot dataset; found {len(roots)}')
    checkpoints=[]
    for file in INPUT.rglob('best.pt'):
        with file.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if digest==BASELINE_SHA: checkpoints.append(file)
    if len(checkpoints)!=1: raise RuntimeError(f'Expected one verified baseline checkpoint; found {len(checkpoints)}')
    return roots[0],checkpoints[0]


# Kiểm tra manifest trước khi huấn luyện.
def validate_manifest(manifest):
    if set(manifest.split)!={'train','val'} or set(manifest.pilot_role)!={'weak_train','weak_val'}:
        raise ValueError('Only weak train/validation are permitted')
    if not ((manifest.split=='train')==(manifest.pilot_role=='weak_train')).all() or manifest.id.duplicated().any():
        raise ValueError('Unexpected role, split or duplicate ID')
    for key in ('camera','group_id'):
        if manifest[key].eq('').any() or manifest.groupby(key).split.nunique().max()!=1: raise ValueError('Camera/sequence leakage')
    for key in ('sha256','raw_sha256','dhash'):
        if manifest[key].eq('').any() or manifest[key].duplicated().any(): raise ValueError('Duplicate/missing '+key)
    counts=manifest.groupby(['split','class_slug']).size()
    for split,n in [('train',800),('val',100)]:
        if len(counts.loc[split])!=31 or not counts.loc[split].eq(n).all(): raise ValueError('Unexpected class counts')


# Tính các chỉ số model trên tập validation.
def evaluate(model, loader, classes, device, name, save=True):
    model.eval();targets=[];predictions=[];loss_sum=0.0;criterion=nn.CrossEntropyLoss()
    with torch.inference_mode():
        for images,labels in loader:
            images,labels=images.to(device),labels.to(device)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                logits=model(images);loss=criterion(logits,labels)
            loss_sum+=float(loss.item())*len(labels)
            targets.extend(labels.cpu().tolist());predictions.extend(logits.argmax(1).cpu().tolist())
    if len(targets)!=len(loader.dataset): raise RuntimeError('Incomplete validation')
    indices=list(range(len(classes)))
    score=float(f1_score(targets,predictions,labels=indices,average='macro',zero_division=0))
    loss=loss_sum/len(targets)
    if save:
        report=classification_report(targets,predictions,labels=indices,target_names=classes,output_dict=True,zero_division=0)
        pd.DataFrame([{'class':c,**report[c]} for c in classes]).to_csv(OUTPUT/(name+'_per_class.csv'),index=False)
        pd.DataFrame(confusion_matrix(targets,predictions,labels=indices),index=classes,columns=classes).to_csv(OUTPUT/(name+'_confusion.csv'))
        summary={'split':'weak_validation','count':len(targets),'macro_f1':score,'loss':loss,'official_test':False}
        (OUTPUT/(name+'_summary.json')).write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(name, 'weak validation macro-F1:',round(score,6),'loss:',round(loss,6),flush=True)
    return score,loss


# Đánh giá huấn luyện với độ phân giải ảnh khác.
def main():
    if not torch.cuda.is_available(): raise RuntimeError('Kaggle GPU unavailable')
    if OUTPUT.exists(): raise RuntimeError('Output already exists; preserve prior results')
    source,checkpoint=locate_input()
    meta=json.loads((source/'results/dataset/pilot_metadata.json').read_text(encoding='utf-8'))
    if meta.get('label_quality')!='weak_sequence_labels' or meta.get('official_metrics') is not False: raise ValueError('Invalid weak-label metadata')
    manifest=pd.read_csv(source/'data/manifests/pilot_manifest.csv',dtype={k:str for k in ('id','camera','group_id','sha256','raw_sha256','dhash')},keep_default_na=False)
    validate_manifest(manifest)
    mapping=json.loads((source/'configs/classes.json').read_text(encoding='utf-8'))['class_to_idx']
    classes=sorted(mapping,key=mapping.get)
    if len(classes)!=31 or [mapping[x] for x in classes]!=list(range(31)): raise ValueError('Invalid class mapping')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if saved.get('architecture')!='resnet18' or saved.get('transform')!='letterbox224-imagenet-v1' or saved.get('class_to_idx')!=mapping or saved.get('epoch')!=27:
        raise ValueError('Invalid baseline checkpoint')
    sys.path.insert(0,str(source/'src'))
    from wildtrack.classification.model import build_model
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    device=torch.device('cuda')
    sets={'train384':ImageFolder(source/'data/processed/train',transform=transform(384,True)),
          'val384':ImageFolder(source/'data/processed/val',transform=transform(384)),
          'val224':ImageFolder(source/'data/processed/val',transform=transform(224))}
    for name,dataset in sets.items():
        split='train' if name.startswith('train') else 'val'
        if dataset.class_to_idx!=mapping or len(dataset)!=int((manifest.split==split).sum()): raise ValueError('Dataset mismatch')
    loaders={name:DataLoader(d,batch_size=BATCH_SIZE,shuffle=name=='train384',num_workers=0,generator=torch.Generator().manual_seed(SEED)) for name,d in sets.items()}
    model=build_model(31).to(device);model.load_state_dict(saved['model']);del saved
    OUTPUT.mkdir(parents=True)
    print('RESOLUTION EXPERIMENT: 224 baseline versus 384, weak validation only; no test.',flush=True)
    print('GPU:',torch.cuda.get_device_name(0),'train',len(sets['train384']),'validation',len(sets['val384']),flush=True)
    baseline_f1,_=evaluate(model,loaders['val224'],classes,device,'baseline_224')
    if abs(baseline_f1-BASELINE_F1)>0.005: raise RuntimeError('Baseline F1 mismatch: investigate input or preprocessing')
    evaluate(model,loaders['val384'],classes,device,'baseline_384_without_finetune')
    config={'seed':SEED,'epochs':EPOCHS,'patience':PATIENCE,'batch_size':BATCH_SIZE,'initialization':'regularized epoch 27','baseline_sha256':BASELINE_SHA,'train_size':384,'val_size':384,'label_smoothing':0.1,'backbone_lr':1e-5,'head_lr':1e-4,'scheduler':'cosine','selection':'weak validation macro-F1','test_evaluated':False,'limitation':'No ground-truth object size or group annotations; small/distant subgroup not measured.'}
    (OUTPUT/'experiment_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    optimizer=torch.optim.AdamW([{'params':[v for k,v in model.named_parameters() if not k.startswith('fc.')],'lr':1e-5},{'params':model.fc.parameters(),'lr':1e-4}],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=EPOCHS)
    scaler=torch.amp.GradScaler('cuda');criterion=nn.CrossEntropyLoss(label_smoothing=.1)
    best=-1.0;bad=0;history=[]
    for epoch in range(1,EPOCHS+1):
        model.train();loss_sum=0.0;seen=0
        for images,labels in loaders['train384']:
            images,labels=images.to(device),labels.to(device);optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda'):
                logits=model(images);loss=criterion(logits,labels)
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
            loss_sum+=float(loss.item())*len(labels);seen+=len(labels)
        if seen!=len(sets['train384']):raise RuntimeError('Incomplete training epoch')
        score,val_loss=evaluate(model,loaders['val384'],classes,device,'epoch_'+str(epoch),save=False)
        row={'epoch':epoch,'train_smoothed_loss':loss_sum/seen,'val_loss':val_loss,'val_macro_f1':score,'backbone_lr':optimizer.param_groups[0]['lr'],'head_lr':optimizer.param_groups[1]['lr']}
        history.append(row)
        with (OUTPUT/'history.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=row);writer.writeheader();writer.writerows(history)
        print(row,flush=True)
        if score>best:
            best=score;bad=0
            torch.save({'architecture':'resnet18','transform':'letterbox384-imagenet-v1','model':model.state_dict(),'class_to_idx':mapping,'epoch':epoch,'config':config},OUTPUT/'best.pt')
        else:bad+=1
        scheduler.step()
        if bad>=PATIENCE:
            print('Early stopping after',bad,'epochs without improvement',flush=True);break
    selected=torch.load(OUTPUT/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(selected['model'])
    evaluate(model,loaders['val384'],classes,device,'resolution384_best')
    print('Complete: weak validation only; object scale subgroup unmeasured; test untouched.',flush=True)


if __name__=='__main__': main()
