"""Adapt to visually reviewed real detector crops while replaying original tight crops."""
import csv
import argparse
import hashlib
import json
import math
import random
import shutil
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import resnet18
from sklearn.metrics import f1_score, accuracy_score

ROOT = Path('/kaggle/working/detector-crop-pilot')


# Chuẩn bị dữ liệu đầu vào trong môi trường Kaggle.
def prepare_input(input_root, output, bundle=None):
    """Kaggle may mount ZIP members directly instead of retaining the archive."""
    input_root, output = Path(input_root), Path(output)
    if output.exists():
        raise FileExistsError(f'Preserve existing experiment output: {output}')
    bundles = [Path(bundle)] if bundle is not None else list(input_root.rglob('context_bundle.zip'))
    if len(bundles) > 1:
        raise ValueError(f'Expected one context bundle; found {len(bundles)}: {bundles}')
    if bundles:
        if not bundles[0].is_file():
            raise FileNotFoundError(f'Context bundle is missing: {bundles[0]}')
        with zipfile.ZipFile(bundles[0]) as z:
            if not all((output/n).resolve().is_relative_to(output.resolve()) for n in z.namelist()):
                raise ValueError('Context bundle contains a path outside the output directory')
            output.mkdir(parents=True)
            z.extractall(output)
        print(f'Input: extracted archive {bundles[0]}',flush=True)
        return
    required = ('classes.json','baseline.pt','tight','context')
    candidates = sorted({p.parent.resolve() for p in input_root.rglob('manifest.json')
                         if all((p.parent/name).exists() for name in required)})
    if len(candidates) != 1:
        raise ValueError(f'Expected one extracted context dataset (manifest.json, classes.json, baseline.pt, tight/, context/); found {len(candidates)} under {input_root}')
    source = candidates[0]
    if output.resolve().is_relative_to(source):
        raise ValueError('Experiment output must be outside the input dataset')
    # Copy into a fresh experiment directory; input data remains read-only.
    output.mkdir(parents=True)
    for name in ('manifest.json','classes.json','baseline.pt','summary.json','tight','context'):
        path = source/name
        if path.is_dir():
            shutil.copytree(path,output/name)
        elif path.is_file():
            shutil.copy2(path,output/name)
    print(f'Input: copied Kaggle-extracted dataset {source}',flush=True)


class Views(Dataset):
    # Khởi tạo dữ liệu và cấu hình cho đối tượng.
    def __init__(self, rows, mapping, mode):
        self.rows, self.mapping, self.mode = rows, mapping, mode

    # Trả số mẫu của dataset.
    def __len__(self): return len(self.rows)

    # Đọc một mẫu và trả tensor cùng nhãn tương ứng.
    def __getitem__(self, index):
        r = self.rows[index]
        view = ('context' if r.get('reviewed_detector_crop') and random.random()<.7 else 'tight') if self.mode=='train' else self.mode
        with Image.open(ROOT/r[view+'_path']) as im:
            im = im.convert('RGB')
            from PIL import ImageOps
            im = ImageOps.pad(im,(224,224),method=Image.Resampling.BILINEAR,color=(0,0,0))
            if self.mode == 'train':
                im = transforms.RandomHorizontalFlip()(im)
                im = transforms.ColorJitter(brightness=.1,contrast=.1,saturation=.05)(im)
            tensor = transforms.functional.to_tensor(im)
            tensor = transforms.functional.normalize(tensor,[.485,.456,.406],[.229,.224,.225])
        return tensor, self.mapping[r['class_slug']]


# Tính các chỉ số model trên tập validation.
def evaluate(model, loader, device):
    truth, predicted = [], []
    model.eval()
    with torch.inference_mode():
        for x,y in loader:
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                logits = model(x.to(device))
            truth.extend(y.tolist()); predicted.extend(logits.argmax(1).cpu().tolist())
    return dict(macro_f1=float(f1_score(truth,predicted,labels=list(range(18)),average='macro',zero_division=0)),
                accuracy=float(accuracy_score(truth,predicted)))


# Huấn luyện bổ sung trên các crop detector đã review.
def main():
    global ROOT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--epochs',type=int,default=15)
    parser.add_argument('--batch-size',type=int,default=64)
    args=parser.parse_args()
    assert 1<=args.epochs<=30 and 1<=args.batch_size<=128
    if args.output: ROOT=args.output.resolve()
    torch.set_num_threads(4)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    prepare_input(Path('/kaggle/input'),ROOT,args.bundle)
    rows = json.loads((ROOT/'manifest.json').read_text())
    overlays=list(Path('/kaggle/input').rglob('detector_overlay.json'))
    if len(overlays)!=1:raise ValueError('Attach exactly one reviewed detector overlay dataset')
    overlay=json.loads(overlays[0].read_text())
    review=json.loads((overlays[0].parent/'all_decisions.json').read_text())
    excluded={(d['id'],d['class_slug']) for d in review if d.get('exclude_source_from_train')}
    if any(d['split']!='train' for d in review if d.get('exclude_source_from_train')):raise ValueError('Cannot remove source validation IDs')
    rows=[r for r in rows if (r['id'],r['class_slug']) not in excluded]
    by_id={(r['id'],r['class_slug']):r for r in rows}
    seen=set()
    for d in overlay:
        key=(d['id'],d['class_slug'])
        if key in seen or key not in by_id or d['decision']!='accept' or not d.get('reviewer'):raise ValueError('Invalid detector crop review')
        seen.add(key);r=by_id[key]
        if d['split']!=r['split'] or d['source_raw_sha256']!=r['raw_sha256']:raise ValueError('Detector source or split mismatch')
        source=(overlays[0].parent/d['path']).resolve()
        if not source.is_relative_to(overlays[0].parent.resolve()) or hashlib.sha256(source.read_bytes()).hexdigest()!=d['sha256']:raise ValueError('Detector crop hash mismatch')
        relative=Path('reviewed_detector')/r['split']/r['class_slug']/(r['id']+'.jpg')
        target=ROOT/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        r.update(context_path=relative.as_posix(),context_sha256=d['sha256'],reviewed_detector_crop=True)
    mapping = json.loads((ROOT/'classes.json').read_text())['class_to_idx']
    assert len(mapping)==18 and set(r['split'] for r in rows)=={'train','val'}
    for field in ('id','sha256','raw_sha256'):
        seen={}
        for r in rows:
            assert r[field] not in seen or seen[r[field]]==r['split']
            seen[r[field]]=r['split']
    assert len({(r['id'],r['class_slug']) for r in rows})==len(rows)
    for r in rows:
        for view,sha in [('tight','sha256'),('context','context_sha256')]:
            path=(ROOT/r[view+'_path']).resolve()
            assert path.is_relative_to(ROOT.resolve()) and hashlib.sha256(path.read_bytes()).hexdigest()==r[sha]
    device=torch.device(args.device)
    assert device.type!='cuda' or torch.cuda.is_available(), 'Use the Kaggle GPU or explicitly request CPU'
    saved=torch.load(ROOT/'baseline.pt',map_location='cpu',weights_only=True)
    assert saved['class_to_idx']==mapping and saved['transform']=='letterbox224-imagenet-v1'
    model=resnet18(weights=None); model.fc=torch.nn.Linear(512,18)
    model.load_state_dict(saved['model']); model.to(device)
    train=[r for r in rows if r['split']=='train']; val=[r for r in rows if r['split']=='val']
    counts=np.bincount([mapping[r['class_slug']] for r in train],minlength=18)
    # Give the reviewed detector examples more exposure without reporting them as new independent IDs.
    sampler=WeightedRandomSampler([(3 if r.get('reviewed_detector_crop') else 1)/counts[mapping[r['class_slug']]] for r in train],len(train),replacement=True,generator=torch.Generator().manual_seed(42))
    loader=DataLoader(Views(train,mapping,'train'),batch_size=args.batch_size,sampler=sampler,num_workers=0)
    detector_val=[r for r in val if r.get('reviewed_detector_crop')]
    if not detector_val:raise ValueError('Need visually reviewed detector validation crops')
    validation={'tight':DataLoader(Views(val,mapping,'tight'),batch_size=args.batch_size,num_workers=0),
                'context':DataLoader(Views(detector_val,mapping,'context'),batch_size=args.batch_size,num_workers=0)}
    baseline={v:evaluate(model,l,device) for v,l in validation.items()}
    print('BASELINE',baseline,flush=True)
    best=sum(v['macro_f1'] for v in baseline.values())/2
    config=dict(seed=42,epochs=args.epochs,device=str(device),batch_size=args.batch_size,freeze_batchnorm_stats=True,selection='mean tight/context validation macro-F1; tight F1 must stay within 0.01 of baseline',
                test_evaluated=False,label_quality='AI-reviewed pilot, no independent expert verification',balanced_sampling=True,
                baseline=baseline,excluded_train_source_count=len(excluded),detector_train_count=sum(bool(r.get('reviewed_detector_crop')) for r in train),
                detector_validation_count=len(detector_val),method='actual detector crops manually AI-reviewed; clean replay; 3x sampler weight for detector-crop IDs; layer4+fc only; frozen BatchNorm',
                baseline_sha256=hashlib.sha256((ROOT/'baseline.pt').read_bytes()).hexdigest())
    # Lưu checkpoint và thông tin của lần huấn luyện.
    def save(epoch,metrics):
        torch.save(dict(architecture='resnet18',transform='letterbox224-imagenet-v1',class_to_idx=mapping,
                        model={k:v.detach().cpu() for k,v in model.state_dict().items()},epoch=epoch,config=config,validation=metrics),ROOT/'best.pt')
    save(0,baseline)
    for name,p in model.named_parameters():p.requires_grad_(name.startswith(('layer4.','fc.')))
    optimizer=torch.optim.AdamW([{'params':model.layer4.parameters(),'lr':2e-6},
                                {'params':model.fc.parameters(),'lr':1e-5}],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
    lossfn=torch.nn.CrossEntropyLoss()
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda'); history=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        # Keep pretrained running statistics fixed while training affine weights.
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm): module.eval()
        total=0
        for x,y in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                loss=lossfn(model(x.to(device)),y.to(device))
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            total+=loss.item()*len(y)
        metrics={v:evaluate(model,l,device) for v,l in validation.items()}
        score=sum(v['macro_f1'] for v in metrics.values())/2
        row=dict(epoch=epoch,train_loss=total/len(train),tight_macro_f1=metrics['tight']['macro_f1'],context_macro_f1=metrics['context']['macro_f1'],mean_macro_f1=score)
        if score>best and metrics['tight']['macro_f1']>=baseline['tight']['macro_f1']-.01:
            best=score;save(epoch,metrics)
        history.append(row); print(row,flush=True); scheduler.step()
        with (ROOT/'history.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(history)
    (ROOT/'training_config.json').write_text(json.dumps(config,indent=2))
    # Keep only reviewable outputs; training images remain in the private input dataset.
    for folder in ('tight','context','reviewed_detector'):
        child=(ROOT/folder).resolve()
        assert child.is_relative_to(ROOT.resolve())
        shutil.rmtree(child)
    (ROOT/'baseline.pt').unlink()
    print('COMPLETE: validation-only paired-view experiment; no official test.',flush=True)


if __name__=='__main__': main()
