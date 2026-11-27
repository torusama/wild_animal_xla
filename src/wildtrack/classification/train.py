"""Train only after manual review/finalization. Select checkpoint by validation macro-F1."""
import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder
from sklearn.metrics import f1_score
from .model import build_model, transform


# Lấy mẫu train với xác suất cân bằng giữa các lớp.
def balanced_sampler(targets, class_count, seed=42):
    """Sample train images with equal expected class probability, with replacement."""
    labels = torch.as_tensor(targets, dtype=torch.long)
    if labels.numel() == 0 or class_count < 1 or labels.min() < 0 or labels.max() >= class_count:
        raise ValueError('Invalid training targets')
    counts = torch.bincount(labels, minlength=class_count)
    if (counts == 0).any():
        raise ValueError('Every class must have a training image')
    weights = counts.double().reciprocal()[labels]
    return WeightedRandomSampler(weights, num_samples=len(labels), replacement=True,
                                 generator=torch.Generator().manual_seed(seed)), counts.tolist()


# Huấn luyện model theo dữ liệu và cấu hình đầu vào.
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--patience',type=int,default=5)
    p.add_argument('--balanced-sampling',action='store_true',help='Use inverse-frequency sampling with replacement on training images only.')
    p.add_argument('--weak-pilot',action='store_true',help='Train a separately prepared provisional dataset with weak sequence labels; never produces official test metrics.')
    args=p.parse_args(); root=args.root.resolve()
    if not 1<=args.epochs<=30 or args.batch_size<1 or args.patience<1: p.error('Invalid training configuration')
    # Finalize is the data contract gate; never train directly from unreviewed staging.
    required=['configs/classes.json','data/manifests/pilot_manifest.csv','results/dataset/pilot_metadata.json'] if args.weak_pilot else ['configs/classes.json','data/manifests/final_manifest.csv','results/dataset/final_summary.json']
    if not all((root/path).exists() for path in required):
        raise RuntimeError('Dataset not finalized, or explicit weak pilot package is incomplete.')
    if args.weak_pilot:
        metadata=json.loads((root/'results/dataset/pilot_metadata.json').read_text(encoding='utf-8'))
        if metadata.get('label_quality')!='weak_sequence_labels' or metadata.get('official_metrics') is not False:
            raise ValueError('Invalid weak-label pilot metadata')
        print('PROVISIONAL PILOT: weak train and validation labels; no official test evaluation.',flush=True)
    mapping=json.loads((root/'configs/classes.json').read_text(encoding='utf-8'))['class_to_idx']
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    datasets={s:ImageFolder(root/'data/processed'/s,transform=transform(s=='train')) for s in ['train','val']}
    for dataset in datasets.values():
        if dataset.class_to_idx!=mapping: raise ValueError('ImageFolder mapping differs from finalized mapping')
    train_sampler=None
    train_counts=torch.bincount(torch.as_tensor(datasets['train'].targets),minlength=len(mapping)).tolist()
    if args.balanced_sampling:
        train_sampler,train_counts=balanced_sampler(datasets['train'].targets,len(mapping))
    loaders={s:DataLoader(d,batch_size=args.batch_size,shuffle=s=='train' and train_sampler is None,
                         sampler=train_sampler if s=='train' else None,num_workers=0,
                         generator=torch.Generator().manual_seed(42)) for s,d in datasets.items()}
    model=build_model(len(mapping),pretrained=True).to(device)
    backbone=[v for k,v in model.named_parameters() if not k.startswith('fc.')]
    optimizer=torch.optim.AdamW([{'params':backbone,'lr':1e-4},{'params':model.fc.parameters(),'lr':1e-3}],weight_decay=1e-4)
    loss_fn=nn.CrossEntropyLoss(); scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    out=root/'results/classifier';out.mkdir(parents=True,exist_ok=True)
    models=root/'models';models.mkdir(exist_ok=True)
    checkpoint=models/'best.pt'
    if checkpoint.exists(): raise FileExistsError('Preserve existing best.pt; choose a fresh experiment root before retraining.')
    config=vars(args).copy();config['root']=str(root);config.update(seed=42,selection='validation_macro_f1',device=str(device),torch=str(torch.__version__),torchvision=str(torchvision.__version__),train_class_counts=dict(zip(datasets['train'].classes,train_counts)))
    (out/'training_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    best=-1;bad=0;history=[]
    for epoch in range(1,args.epochs+1):
        row={'epoch':epoch}
        for split,loader in loaders.items():
            training=split=='train';model.train(training);total_loss=0;targets=[];predictions=[]
            for images,labels in loader:
                images,labels=images.to(device),labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(training),torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                    logits=model(images);loss=loss_fn(logits,labels)
                if training:
                    scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
                total_loss+=loss.item()*len(labels)
                targets.extend(labels.cpu().tolist());predictions.extend(logits.detach().argmax(1).cpu().tolist())
            row[split+'_loss']=total_loss/len(loader.dataset)
            row[split+'_macro_f1']=f1_score(targets,predictions,labels=list(range(len(mapping))),average='macro',zero_division=0)
        history.append(row)
        with (out/'history.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=row);writer.writeheader();writer.writerows(history)
        print(row,flush=True)
        if row['val_macro_f1']>best:
            best=row['val_macro_f1'];bad=0
            torch.save(dict(architecture='resnet18',transform='letterbox224-imagenet-v1',model=model.state_dict(),
                            optimizer=optimizer.state_dict(),class_to_idx=mapping,epoch=epoch,config=config),checkpoint)
        else: bad+=1
        if bad>=args.patience: break


if __name__=='__main__': main()
