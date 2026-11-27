"""Controlled weak-label pilot: smoothing and LR decay; validation only, never test."""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

INPUT = Path('/kaggle/input')
OUTPUT = Path('/kaggle/working/wildtrack-regularized-pilot')
BASELINE_SHA = '25760327224682179b9496c2aaa9fb62ddfc2da1a26a4dc6c7e428c1ec7f4abc'
EPOCHS = 35
PATIENCE = 12
BATCH_SIZE = 64
SEED = 42


# Kiểm tra nhãn, đường dẫn và split trong manifest.
def check_manifest(manifest):
    if set(manifest.pilot_role) != {'weak_train', 'weak_val'} or set(manifest.split) != {'train', 'val'}:
        raise ValueError('Only the weak train/validation pilot is permitted')
    if not ((manifest.pilot_role == 'weak_train') == (manifest.split == 'train')).all():
        raise ValueError('Pilot role and split disagree')
    if manifest.id.duplicated().any():
        raise ValueError('Duplicate image ID')
    for group in ('camera', 'group_id'):
        if manifest[group].eq('').any() or manifest.groupby(group).split.nunique().max() != 1:
            raise ValueError('Camera or sequence leakage')
    for key in ('raw_sha256', 'sha256', 'dhash'):
        if manifest[key].eq('').any() or manifest[key].duplicated().any():
            raise ValueError('Duplicate or missing ' + key)
    counts = manifest.groupby(['split', 'class_slug']).size()
    for split, count in [('train', 800), ('val', 100)]:
        if len(counts.loc[split]) != 31 or not counts.loc[split].eq(count).all():
            raise ValueError('Unexpected pilot class counts')


# Tìm thư mục gốc của dữ liệu thí nghiệm.
def source_root():
    candidates = []
    for path in INPUT.rglob('pilot_manifest.csv'):
        root = path.parents[2]
        if (root/'configs/classes.json').is_file() and (root/'data/processed').is_dir() and (root/'src/wildtrack/classification/model.py').is_file():
            candidates.append(root)
    if len(candidates) != 1:
        raise RuntimeError(f'Expected exactly one pilot dataset, found {len(candidates)}')
    return candidates[0]


# Tìm checkpoint gốc để so sánh hoặc khởi tạo.
def baseline_checkpoint():
    matches = []
    for path in INPUT.rglob('best.pt'):
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest == BASELINE_SHA:
            matches.append(path)
    if len(matches) != 1:
        raise RuntimeError(f'Expected one verified epoch-31 baseline checkpoint, found {len(matches)}')
    return matches[0]


# Gom các mẫu và nhãn cho thí nghiệm.
def collect(model, loader, device):
    model.eval()
    truth, predicted = [], []
    loss_total = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                logits = model(images)
                loss = criterion(logits, labels)
            loss_total += float(loss.item()) * len(labels)
            truth.extend(labels.cpu().tolist())
            predicted.extend(logits.argmax(1).cpu().tolist())
    if len(truth) != len(loader.dataset):
        raise RuntimeError('Validation did not cover the whole split')
    return truth, predicted, loss_total / len(truth)


# Lưu kết quả đánh giá trên validation.
def save_validation(name, model, loader, classes, device):
    truth, predicted, loss = collect(model, loader, device)
    labels = list(range(len(classes)))
    report = classification_report(truth, predicted, labels=labels, target_names=classes, output_dict=True, zero_division=0)
    f1 = float(f1_score(truth, predicted, labels=labels, average='macro', zero_division=0))
    pd.DataFrame([{'class': c, **report[c]} for c in classes]).to_csv(OUTPUT/(name+'_per_class.csv'), index=False)
    pd.DataFrame(confusion_matrix(truth, predicted, labels=labels), index=classes, columns=classes).to_csv(OUTPUT/(name+'_confusion.csv'))
    (OUTPUT/(name+'_summary.json')).write_text(json.dumps({'split':'weak_validation', 'count':len(truth), 'macro_f1':f1, 'loss':loss, 'official_test':False}, indent=2), encoding='utf-8')
    print(f'{name} weak validation: macro-F1={f1:.6f}, loss={loss:.6f}', flush=True)
    return f1


# Huấn luyện model hiện diện có regularization.
def main():
    if not torch.cuda.is_available():
        raise RuntimeError('Kaggle GPU unavailable')
    if OUTPUT.exists():
        raise RuntimeError('Output already exists; preserve previous results')
    source = source_root()
    metadata = json.loads((source/'results/dataset/pilot_metadata.json').read_text(encoding='utf-8'))
    if metadata.get('label_quality') != 'weak_sequence_labels' or metadata.get('official_metrics') is not False:
        raise ValueError('Invalid pilot provenance')
    manifest = pd.read_csv(source/'data/manifests/pilot_manifest.csv', dtype={'id':str, 'camera':str, 'group_id':str, 'sha256':str, 'raw_sha256':str, 'dhash':str}, keep_default_na=False)
    check_manifest(manifest)
    mapping = json.loads((source/'configs/classes.json').read_text(encoding='utf-8'))['class_to_idx']
    classes = sorted(mapping, key=mapping.get)
    if len(classes) != 31 or list(mapping[c] for c in classes) != list(range(31)):
        raise ValueError('Invalid class mapping')
    sys.path.insert(0, str(source/'src'))
    from wildtrack.classification.model import build_model, transform

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')
    datasets = {s: ImageFolder(source/'data/processed'/s, transform=transform(s == 'train')) for s in ('train', 'val')}
    for split, dataset in datasets.items():
        if dataset.class_to_idx != mapping or len(dataset) != int((manifest.split == split).sum()):
            raise ValueError('ImageFolder does not match pilot mapping/count')
    loaders = {s: DataLoader(d, batch_size=BATCH_SIZE, shuffle=s == 'train', num_workers=0,
                              generator=torch.Generator().manual_seed(SEED)) for s, d in datasets.items()}
    baseline_path = baseline_checkpoint()
    saved = torch.load(baseline_path, map_location='cpu', weights_only=True)
    if saved.get('epoch') != 31 or saved.get('class_to_idx') != mapping or saved.get('architecture') != 'resnet18' or saved.get('transform') != 'letterbox224-imagenet-v1':
        raise ValueError('Unexpected baseline checkpoint')
    OUTPUT.mkdir(parents=True)
    print('WEAK-LABEL EXPERIMENT. No test data or official test evaluation.', flush=True)
    print('GPU:', torch.cuda.get_device_name(0), 'train:', len(datasets['train']), 'val:', len(datasets['val']), flush=True)
    baseline = build_model(31).to(device)
    baseline.load_state_dict(saved['model'])
    del saved
    baseline_f1 = save_validation('baseline_epoch31', baseline, loaders['val'], classes, device)
    if abs(baseline_f1 - 0.6918888019744771) > 0.005:
        raise RuntimeError('Baseline validation does not match prior run; investigate input or preprocessing')
    del baseline
    torch.cuda.empty_cache()

    # Start from the same ImageNet initialization as the baseline, not the epoch-31 checkpoint.
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    model = build_model(31, pretrained=True).to(device)
    backbone = [v for k, v in model.named_parameters() if not k.startswith('fc.')]
    optimizer = torch.optim.AdamW([{'params':backbone, 'lr':1e-4}, {'params':model.fc.parameters(), 'lr':1e-3}], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler('cuda')
    config = {'seed':SEED, 'epochs':EPOCHS, 'patience':PATIENCE, 'batch_size':BATCH_SIZE,
              'label_smoothing':0.1, 'scheduler':'cosine', 'initialization':'ImageNet',
              'selection':'weak validation macro-F1', 'baseline_sha256':BASELINE_SHA,
              'baseline_weak_val_macro_f1':baseline_f1, 'test_evaluated':False}
    (OUTPUT/'experiment_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    best = -1.0; bad = 0; history = []
    for epoch in range(1, EPOCHS+1):
        model.train(); train_loss = 0.0; seen = 0
        for images, labels in loaders['train']:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda'):
                logits = model(images); loss = criterion(logits, labels)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            train_loss += float(loss.item()) * len(labels); seen += len(labels)
        if seen != len(datasets['train']):
            raise RuntimeError('Training did not cover the whole split')
        truth, predicted, val_loss = collect(model, loaders['val'], device)
        val_f1 = float(f1_score(truth, predicted, labels=list(range(31)), average='macro', zero_division=0))
        row = {'epoch':epoch, 'train_smoothed_loss':train_loss/seen, 'val_loss':val_loss, 'val_macro_f1':val_f1,
               'backbone_lr':optimizer.param_groups[0]['lr'], 'head_lr':optimizer.param_groups[1]['lr']}
        history.append(row)
        with (OUTPUT/'history.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=row); writer.writeheader(); writer.writerows(history)
        print(row, flush=True)
        if val_f1 > best:
            best = val_f1; bad = 0
            torch.save({'architecture':'resnet18', 'transform':'letterbox224-imagenet-v1', 'model':model.state_dict(),
                        'class_to_idx':mapping, 'epoch':epoch, 'config':config}, OUTPUT/'best.pt')
        else:
            bad += 1
        scheduler.step()
        if bad >= PATIENCE:
            print('Early stopping after', bad, 'epochs without improvement', flush=True)
            break
    selected = torch.load(OUTPUT/'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(selected['model'])
    save_validation('regularized_best', model, loaders['val'], classes, device)
    print('Complete: validation is weak-labelled; test remains untouched.', flush=True)


if __name__ == '__main__':
    main()
