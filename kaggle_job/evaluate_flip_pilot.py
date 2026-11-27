"""Compare baseline and horizontal-flip averaging on the existing weak validation only."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

INPUT=Path('/kaggle/input')
OUTPUT=Path('/kaggle/working/wildtrack-flip-validation')
EXPECTED_SHA='abf2b50ac918be13f78184c456ab5857758b0c2fcac6079c62818fd8770bfb7d'
EXPECTED_BASELINE_F1=0.7891980969017777


# Đo ảnh hưởng của phép lật ảnh đối với model thử nghiệm.
def main():
    if not torch.cuda.is_available(): raise RuntimeError('Kaggle GPU unavailable')
    if OUTPUT.exists(): raise RuntimeError('Output exists; preserve previous run')
    roots=[]
    for path in INPUT.rglob('pilot_manifest.csv'):
        root=path.parents[2]
        if (root/'configs/classes.json').is_file() and (root/'data/processed/val').is_dir() and (root/'src/wildtrack/classification/model.py').is_file(): roots.append(root)
    if len(roots)!=1: raise RuntimeError('Expected one pilot dataset')
    source=roots[0]
    matches=[]
    for path in INPUT.rglob('best.pt'):
        with path.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if digest==EXPECTED_SHA: matches.append(path)
    if len(matches)!=1: raise RuntimeError('Expected one verified 384 checkpoint')
    metadata=json.loads((source/'results/dataset/pilot_metadata.json').read_text(encoding='utf-8'))
    if metadata.get('label_quality')!='weak_sequence_labels' or metadata.get('official_metrics') is not False: raise ValueError('Invalid pilot metadata')
    manifest=pd.read_csv(source/'data/manifests/pilot_manifest.csv',dtype={k:str for k in ('id','camera','group_id','sha256','raw_sha256','dhash','local_name')},keep_default_na=False)
    if set(manifest.split)!={'train','val'} or set(manifest.pilot_role)!={'weak_train','weak_val'} or not ((manifest.split=='train')==(manifest.pilot_role=='weak_train')).all(): raise ValueError('Unexpected role or test data')
    if manifest.id.duplicated().any(): raise ValueError('Duplicate IDs')
    for key in ('camera','group_id'):
        if manifest[key].eq('').any() or manifest.groupby(key).split.nunique().max()!=1: raise ValueError('Camera/sequence leakage')
    for key in ('sha256','raw_sha256','dhash'):
        if manifest[key].eq('').any() or manifest[key].duplicated().any(): raise ValueError('Duplicate/missing '+key)
    mapping=json.loads((source/'configs/classes.json').read_text(encoding='utf-8'))['class_to_idx']
    classes=sorted(mapping,key=mapping.get)
    if len(classes)!=31 or [mapping[c] for c in classes]!=list(range(31)): raise ValueError('Invalid class mapping')
    saved=torch.load(matches[0],map_location='cpu',weights_only=True)
    if saved.get('architecture')!='resnet18' or saved.get('transform')!='letterbox384-imagenet-v1' or saved.get('class_to_idx')!=mapping or saved.get('epoch')!=4: raise ValueError('Invalid checkpoint')
    sys.path.insert(0,str(source/'src'))
    from wildtrack.classification.model import build_model
    from PIL import Image,ImageOps
    from torchvision import transforms
    class Letterbox384:
        # Áp dụng phép tiền xử lý đã cấu hình lên ảnh đầu vào.
        def __call__(self,image):return ImageOps.pad(image.convert('RGB'),(384,384),method=Image.Resampling.BILINEAR,color=(0,0,0))
    transform=transforms.Compose([Letterbox384(),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    dataset=ImageFolder(source/'data/processed/val',transform=transform)
    if dataset.class_to_idx!=mapping or len(dataset)!=3100: raise ValueError('Unexpected validation dataset')
    val=manifest[manifest.split=='val']
    if len(val)!=3100 or val.local_name.duplicated().any() or set(val.local_name)!={Path(p).name for p,_ in dataset.samples}: raise ValueError('Validation IDs do not match manifest')
    name_to_id=dict(zip(val.local_name,val.id))
    loader=DataLoader(dataset,batch_size=32,shuffle=False,num_workers=0)
    device=torch.device('cuda');model=build_model(31).to(device);model.load_state_dict(saved['model']);model.eval();del saved
    print('384 baseline vs horizontal-flip mean; weak validation only, no official test.',flush=True)
    print('GPU:',torch.cuda.get_device_name(0),'validation:',len(dataset),flush=True)
    truth=[];original=[];flipmean=[]
    with torch.inference_mode():
        for images,labels in loader:
            images=images.to(device)
            with torch.autocast(device_type='cuda'):
                p=model(images).float().softmax(1)
                q=model(torch.flip(images,dims=[3])).float().softmax(1)
            truth.extend(labels.tolist());original.extend(p.argmax(1).cpu().tolist());flipmean.extend(((p+q)/2).argmax(1).cpu().tolist())
    if len(truth)!=len(dataset): raise RuntimeError('Incomplete validation')
    labels=list(range(31))
    old=float(f1_score(truth,original,labels=labels,average='macro',zero_division=0))
    new=float(f1_score(truth,flipmean,labels=labels,average='macro',zero_division=0))
    print('Baseline macro-F1:',round(old,6),'flip-average macro-F1:',round(new,6),flush=True)
    if abs(old-EXPECTED_BASELINE_F1)>0.005: raise RuntimeError('Baseline mismatch: check model and preprocessing')
    OUTPUT.mkdir(parents=True)
    summary={'split':'weak_validation','count':len(truth),'baseline_macro_f1':old,'flip_mean_macro_f1':new,'difference':new-old,'checkpoint_sha256':EXPECTED_SHA,'test_evaluated':False,'warning':'Exploratory results on previously reused weak validation; no independent test or distant-animal labels.'}
    (OUTPUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    for name,pred in [('baseline',original),('flip_mean',flipmean)]:
        report=classification_report(truth,pred,labels=labels,target_names=classes,output_dict=True,zero_division=0)
        pd.DataFrame([{'class':c,**report[c]} for c in classes]).to_csv(OUTPUT/(name+'_per_class.csv'),index=False)
        pd.DataFrame(confusion_matrix(truth,pred,labels=labels),index=classes,columns=classes).to_csv(OUTPUT/(name+'_confusion.csv'))
    pd.DataFrame({'id':[name_to_id[Path(path).name] for path,_ in dataset.samples],'true_weak':[classes[i] for i in truth],'baseline':[classes[i] for i in original],'flip_mean':[classes[i] for i in flipmean]}).to_csv(OUTPUT/'paired_predictions.csv',index=False)
    print('Complete. Neither test nor frame-level location/group metrics evaluated.',flush=True)


if __name__=='__main__': main()
