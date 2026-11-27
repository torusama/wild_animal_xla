"""Fine-tune crop robustness with clean replay and a frozen reference teacher."""
import copy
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
from PIL import Image, ImageOps, ImageFilter
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import resnet18
from sklearn.metrics import f1_score, accuracy_score

ROOT = Path('/kaggle/working/crop-consistency')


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
        label=self.mapping[r['class_slug']]
        # Đọc ảnh hoặc dữ liệu cần cho bước xử lý.
        def load(view):
            with Image.open(ROOT/r[view+'_path']) as im:return im.convert('RGB')
        # Chuyển ảnh đã chuẩn bị thành tensor đầu vào.
        def tensor(im):
            im=ImageOps.pad(im,(224,224),method=Image.Resampling.BILINEAR,color=(0,0,0))
            return transforms.functional.normalize(transforms.functional.to_tensor(im),[.485,.456,.406],[.229,.224,.225])
        if self.mode=='train':
            clean=load('tight')
            view=load('context' if random.random()<.6 else 'tight')
            # Moderate boundary shifts and reduced detail emulate imperfect proposals.
            w,h=view.size
            margins=[random.uniform(0,.06) for _ in range(4)]
            view=view.crop((round(w*margins[0]),round(h*margins[1]),round(w*(1-margins[2])),round(h*(1-margins[3]))))
            if random.random()<.35:
                side=random.choice([64,96,128]);view.thumbnail((side,side),Image.Resampling.BILINEAR)
            if random.random()<.15:view=view.filter(ImageFilter.GaussianBlur(.5))
            view=transforms.ColorJitter(brightness=.12,contrast=.12,saturation=.1)(view)
            if random.random()<.5:clean=ImageOps.mirror(clean);view=ImageOps.mirror(view)
            return tensor(clean),tensor(view),label
        view=load('context' if self.mode=='stress' else self.mode)
        if self.mode=='stress':view.thumbnail((96,96),Image.Resampling.BILINEAR)
        return tensor(view),label


# Tính loss nhất quán giữa các view của cùng ảnh.
def consistency_loss(student_clean,student_crop,teacher_clean,labels):
    """Use ground truth for both views; distill only where teacher agrees with it."""
    ce=(torch.nn.functional.cross_entropy(student_clean,labels)+
        torch.nn.functional.cross_entropy(student_crop,labels))/2
    mask=teacher_clean.argmax(1)==labels
    if mask.any():
        t=2.
        kd=torch.nn.functional.kl_div((student_crop[mask]/t).log_softmax(1),
                                     (teacher_clean[mask]/t).softmax(1),reduction='batchmean')*t*t
    else:kd=student_crop.sum()*0
    return ce+.5*kd


# Gộp chỉ số validation để chọn checkpoint.
def validation_score(metrics):
    values=[float(v['macro_f1']) for v in metrics.values()]
    if not values or not all(math.isfinite(v) and 0<=v<=1 for v in values):
        raise ValueError('Invalid validation macro-F1')
    return sum(values)/len(values)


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


# Huấn luyện model với loss nhất quán giữa các crop.
def main():
    global ROOT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--epochs',type=int,default=12)
    parser.add_argument('--batch-size',type=int,default=64)
    args=parser.parse_args()
    assert 1<=args.epochs<=30 and 1<=args.batch_size<=128
    if args.output: ROOT=args.output.resolve()
    torch.set_num_threads(4)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    prepare_input(Path('/kaggle/input'),ROOT,args.bundle)
    rows = json.loads((ROOT/'manifest.json').read_text())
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
    teacher=copy.deepcopy(model).eval()
    for p in teacher.parameters():p.requires_grad_(False)
    for name,p in model.named_parameters():p.requires_grad_(name.startswith(('layer4.','fc.')))
    train=[r for r in rows if r['split']=='train']; val=[r for r in rows if r['split']=='val']
    counts=np.bincount([mapping[r['class_slug']] for r in train],minlength=18)
    sampler=WeightedRandomSampler([1/counts[mapping[r['class_slug']]] for r in train],len(train),replacement=True,generator=torch.Generator().manual_seed(42))
    loader=DataLoader(Views(train,mapping,'train'),batch_size=args.batch_size,sampler=sampler,num_workers=0)
    validation={v:DataLoader(Views(val,mapping,v),batch_size=args.batch_size,num_workers=0) for v in ('tight','context','stress')}
    baseline={v:evaluate(model,l,device) for v,l in validation.items()}
    print('BASELINE',baseline,flush=True)
    best=validation_score(baseline)
    config=dict(seed=42,epochs=args.epochs,device=str(device),batch_size=args.batch_size,freeze_batchnorm_stats=True,selection='mean tight/context/stress validation macro-F1; tight F1 must stay within 0.005 of baseline',
                method='layer4+fc only; clean replay CE plus perturbed crop CE and teacher KL on teacher-correct labels; temperature 2; KL weight 0.5',
                test_evaluated=False,label_quality='AI-reviewed pilot, no independent expert verification',balanced_sampling=True,
                baseline=baseline,baseline_sha256=hashlib.sha256((ROOT/'baseline.pt').read_bytes()).hexdigest())
    # Lưu checkpoint và thông tin của lần huấn luyện.
    def save(epoch,metrics):
        torch.save(dict(architecture='resnet18',transform='letterbox224-imagenet-v1',class_to_idx=mapping,
                        model={k:v.detach().cpu() for k,v in model.state_dict().items()},epoch=epoch,config=config,validation=metrics),ROOT/'best.pt')
    save(0,baseline)
    optimizer=torch.optim.AdamW([{'params':model.layer4.parameters(),'lr':5e-6},
                                {'params':model.fc.parameters(),'lr':1e-5}],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda'); history=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        # Keep pretrained running statistics fixed while training affine weights.
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm): module.eval()
        total=0
        for clean,crop,y in loader:
            clean,crop,y=clean.to(device),crop.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                with torch.no_grad():reference=teacher(clean)
                loss=consistency_loss(model(clean),model(crop),reference,y)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            total+=loss.item()*len(y)
        metrics={v:evaluate(model,l,device) for v,l in validation.items()}
        score=validation_score(metrics)
        row=dict(epoch=epoch,train_loss=total/len(train),tight_macro_f1=metrics['tight']['macro_f1'],context_macro_f1=metrics['context']['macro_f1'],stress_macro_f1=metrics['stress']['macro_f1'],mean_macro_f1=score)
        if score>best and metrics['tight']['macro_f1']>=baseline['tight']['macro_f1']-.005:
            best=score;save(epoch,metrics)
        history.append(row); print(row,flush=True); scheduler.step()
        with (ROOT/'history.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(history)
    chosen=torch.load(ROOT/'best.pt',map_location='cpu',weights_only=True)
    config['selected_epoch']=chosen['epoch']
    config['selected_validation']=chosen['validation']
    (ROOT/'training_config.json').write_text(json.dumps(config,indent=2))
    # Keep only reviewable outputs; training images remain in the private input dataset.
    for folder in ('tight','context'):
        child=(ROOT/folder).resolve()
        assert child.is_relative_to(ROOT.resolve())
        shutil.rmtree(child)
    (ROOT/'baseline.pt').unlink()
    print('COMPLETE: validation-only paired-view experiment; no official test.',flush=True)


if __name__=='__main__': main()
