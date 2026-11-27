"""Weak-label experiment: compare whole frames with precomputed animal crops."""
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
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

INPUT = Path('/kaggle/input')
OUTPUT = Path('/kaggle/working/wildtrack-crop-pilot')
BASELINE_SHA = 'abf2b50ac918be13f78184c456ab5857758b0c2fcac6079c62818fd8770bfb7d'
SEED = 42
EPOCHS = 12
PATIENCE = 4
BATCH_SIZE = 32


class Letterbox:
    # Áp dụng phép tiền xử lý đã cấu hình lên ảnh đầu vào.
    def __call__(self, im):
        return ImageOps.pad(im.convert('RGB'), (384, 384), method=Image.Resampling.BILINEAR, color=(0, 0, 0))


# Tạo chuỗi tiền xử lý cho ảnh train hoặc đánh giá.
def make_transform(training):
    steps = [Letterbox()]
    if training:
        steps += [transforms.RandomHorizontalFlip(), transforms.ColorJitter(brightness=.15, contrast=.15)]
    return transforms.Compose(steps + [transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])


# Cắt đối tượng từ ảnh theo vùng đã chọn.
def crop_image(image, box, padding=.1):
    """MD box is normalized x/y/width/height; pad and clip to image boundaries."""
    x, y, w, h = box
    left = max(0, int((x - padding * w) * image.width))
    top = max(0, int((y - padding * h) * image.height))
    right = min(image.width, int(np.ceil((x + (1 + padding) * w) * image.width - 1e-9)))
    bottom = min(image.height, int(np.ceil((y + (1 + padding) * h) * image.height - 1e-9)))
    if right <= left or bottom <= top:
        raise ValueError('Invalid cropped region')
    return image.crop((left, top, right, bottom))


class PilotDataset(Dataset):
    # Khởi tạo dữ liệu và cấu hình cho đối tượng.
    def __init__(self, source, rows, mapping, mode):
        self.source, self.rows, self.mapping, self.mode = source, rows, mapping, mode
        self.transform = make_transform(mode == 'train')

    # Trả số mẫu của dataset.
    def __len__(self):
        return len(self.rows)

    # Đọc một mẫu và trả tensor cùng nhãn tương ứng.
    def __getitem__(self, index):
        row = self.rows[index]
        path = self.source / 'data/processed' / row['relative_path']
        with Image.open(path) as file:
            image = file.convert('RGB')
        box = row['box']
        use_crop = box is not None and (self.mode == 'crop' or
            (self.mode == 'train' and row['class_slug'] != 'background' and random.random() < .7))
        if use_crop:
            image = crop_image(image, box)
        return self.transform(image), self.mapping[row['class_slug']], index


# Tìm các gói dữ liệu cần cho thí nghiệm.
def locate_inputs():
    roots = [p.parents[2] for p in INPUT.rglob('pilot_manifest.csv')
             if (p.parents[2] / 'configs/classes.json').is_file() and (p.parents[2] / 'data/processed').is_dir()]
    boxes = list(INPUT.rglob('pilot_boxes.csv'))
    checkpoints = []
    for p in INPUT.rglob('best.pt'):
        with p.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() == BASELINE_SHA:
                checkpoints.append(p)
    if len(roots) != 1 or len(boxes) != 1 or len(checkpoints) != 1:
        raise RuntimeError(f'Unexpected inputs: {len(roots)} pilots, {len(boxes)} box tables, {len(checkpoints)} checkpoints')
    return roots[0], boxes[0], checkpoints[0]


# Nạp và kiểm tra các dòng manifest.
def load_rows(source, box_path):
    manifest = pd.read_csv(source / 'data/manifests/pilot_manifest.csv', dtype=str, keep_default_na=False)
    boxes = pd.read_csv(box_path, dtype=str, keep_default_na=False)
    if len(manifest) != 27900 or manifest.id.duplicated().any() or boxes.id.duplicated().any():
        raise ValueError('Unexpected manifest or duplicate IDs')
    if set(manifest.pilot_role) != {'weak_train', 'weak_val'} or set(manifest.split) != {'train', 'val'}:
        raise ValueError('Only weak train and val are permitted')
    if not ((manifest.split == 'train') == (manifest.pilot_role == 'weak_train')).all():
        raise ValueError('Incorrect split')
    for key in ('camera', 'group_id'):
        if manifest[key].eq('').any() or manifest.groupby(key).split.nunique().max() != 1:
            raise ValueError('Camera or sequence leakage')
    for key in ('sha256', 'raw_sha256', 'dhash'):
        if manifest[key].eq('').any() or manifest[key].duplicated().any():
            raise ValueError('Duplicate or missing ' + key)
    merged = manifest.merge(boxes, on=['id', 'split', 'class_slug'], how='outer', validate='one_to_one', indicator=True)
    if len(merged) != len(manifest) or not merged['_merge'].eq('both').all():
        raise ValueError('Box table does not match pilot')
    rows = []
    for row in merged.to_dict('records'):
        if row['confidence']:
            box = tuple(float(row[k]) for k in ('x', 'y', 'w', 'h'))
            if not all(0 <= v <= 1 for v in box) or box[2] <= 0 or box[3] <= 0:
                raise ValueError('Invalid box')
            row['box'] = box
        else:
            row['box'] = None
        rows.append(row)
    return rows


# Tính các chỉ số model trên tập validation.
def evaluate(model, loader, classes, device, name, save=True):
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    model.eval(); targets = []; predictions = []; indexes = []; loss_sum = 0
    with torch.inference_mode():
        for images, labels, index in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                logits = model(images); loss = nn.functional.cross_entropy(logits, labels)
            loss_sum += float(loss.item()) * len(labels)
            targets.extend(labels.cpu().tolist()); predictions.extend(logits.argmax(1).cpu().tolist()); indexes.extend(index.tolist())
    if len(targets) != len(loader.dataset):
        raise RuntimeError('Incomplete validation')
    indices = list(range(len(classes)))
    score = float(f1_score(targets, predictions, labels=indices, average='macro', zero_division=0))
    loss = loss_sum / len(targets)
    if save:
        report = classification_report(targets, predictions, labels=indices, target_names=classes, output_dict=True, zero_division=0)
        pd.DataFrame([{'class': c, **report[c]} for c in classes]).to_csv(OUTPUT / (name + '_per_class.csv'), index=False)
        pd.DataFrame(confusion_matrix(targets, predictions, labels=indices), index=classes, columns=classes).to_csv(OUTPUT / (name + '_confusion.csv'))
        pd.DataFrame([{'id': loader.dataset.rows[i]['id'], 'true_weak': classes[t], 'prediction': classes[p],
                       'has_box': loader.dataset.rows[i]['box'] is not None,
                       'box_area_fraction': (loader.dataset.rows[i]['box'][2] * loader.dataset.rows[i]['box'][3]
                                             if loader.dataset.rows[i]['box'] else None)}
                      for i, t, p in zip(indexes, targets, predictions)]).to_csv(OUTPUT / (name + '_predictions.csv'), index=False)
        small = [j for j, i in enumerate(indexes) if loader.dataset.rows[i]['box'] is not None
                 and loader.dataset.rows[i]['box'][2] * loader.dataset.rows[i]['box'][3] <= .04]
        if small:
            subset_targets = [targets[j] for j in small]; subset_predictions = [predictions[j] for j in small]
            subgroup = {'criterion': 'precomputed top animal box <= 4% of frame; estimated, not verified animal size',
                        'count': len(small), 'weak_label_accuracy': sum(t == p for t, p in zip(subset_targets, subset_predictions)) / len(small),
                        'macro_f1_present_classes': float(f1_score(subset_targets, subset_predictions,
                            labels=sorted(set(subset_targets)), average='macro', zero_division=0)),
                        'classes_with_samples': len(set(subset_targets))}
            (OUTPUT / (name + '_small_box_summary.json')).write_text(json.dumps(subgroup, indent=2), encoding='utf-8')
        (OUTPUT / (name + '_summary.json')).write_text(json.dumps({'split': 'weak_validation', 'count': len(targets),
            'macro_f1': score, 'loss': loss, 'official_test': False}, indent=2), encoding='utf-8')
    print(name, 'weak validation macro-F1', round(score, 6), 'loss', round(loss, 6), flush=True)
    return score, loss


# Huấn luyện model thử nghiệm trên crop động vật.
def main():
    if not torch.cuda.is_available(): raise RuntimeError('Kaggle GPU unavailable')
    if OUTPUT.exists(): raise RuntimeError('Output exists')
    source, box_path, checkpoint = locate_inputs()
    metadata = json.loads((source / 'results/dataset/pilot_metadata.json').read_text(encoding='utf-8'))
    if metadata.get('label_quality') != 'weak_sequence_labels' or metadata.get('official_metrics') is not False:
        raise ValueError('Unexpected metadata')
    mapping = json.loads((source / 'configs/classes.json').read_text(encoding='utf-8'))['class_to_idx']
    classes = sorted(mapping, key=mapping.get)
    if len(classes) != 31 or [mapping[x] for x in classes] != list(range(31)): raise ValueError('Invalid class mapping')
    rows = load_rows(source, box_path)
    sets = {name: PilotDataset(source, [r for r in rows if r['split'] == split], mapping, mode)
            for name, split, mode in [('train', 'train', 'train'), ('whole', 'val', 'whole'), ('crop', 'val', 'crop')]}
    if [len(sets[x]) for x in ('train', 'whole', 'crop')] != [24800, 3100, 3100]: raise ValueError('Unexpected split sizes')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved.get('architecture') != 'resnet18' or saved.get('transform') != 'letterbox384-imagenet-v1' or saved.get('class_to_idx') != mapping or saved.get('epoch') != 4:
        raise ValueError('Unexpected 384 baseline')
    sys.path.insert(0, str(source / 'src'))
    from wildtrack.classification.model import build_model
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')
    loaders = {name: DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=name == 'train', num_workers=2,
               generator=torch.Generator().manual_seed(SEED)) for name, dataset in sets.items()}
    model = build_model(31).to(device); model.load_state_dict(saved['model']); del saved
    OUTPUT.mkdir(parents=True)
    print('CROP PILOT: top precomputed animal box, full-frame fallback; weak labels; no test', flush=True)
    baseline, _ = evaluate(model, loaders['whole'], classes, device, 'baseline_whole')
    if abs(baseline - .7891980969017777) > .005: raise RuntimeError('Baseline differs from previous job')
    evaluate(model, loaders['crop'], classes, device, 'baseline_crop')
    config = {'seed': SEED, 'epochs': EPOCHS, 'patience': PATIENCE, 'batch_size': BATCH_SIZE,
        'baseline_sha256': BASELINE_SHA, 'initialization': '384 epoch 4', 'threshold': .2, 'crop_padding': .1,
        'train_crop_probability': .7, 'crop_selection': 'highest confidence animal box',
        'background_train': 'whole image', 'no_box': 'whole image fallback',
        'selection': 'weak validation crop macro-F1', 'test_evaluated': False,
        'limitation': 'precomputed detector boxes; weak sequence labels; single top crop; no independent test or verified small-animal subgroup'}
    (OUTPUT / 'experiment_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    optimizer = torch.optim.AdamW([{'params': [v for k, v in model.named_parameters() if not k.startswith('fc.')], 'lr': 1e-5},
                                  {'params': model.fc.parameters(), 'lr': 1e-4}], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler('cuda'); criterion = nn.CrossEntropyLoss(label_smoothing=.1)
    best = -1; bad = 0; history = []
    for epoch in range(1, EPOCHS + 1):
        model.train(); loss_sum = 0; seen = 0
        for images, labels, _ in loaders['train']:
            images, labels = images.to(device), labels.to(device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda'):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            loss_sum += float(loss.item()) * len(labels); seen += len(labels)
        if seen != len(sets['train']): raise RuntimeError('Incomplete training epoch')
        score, val_loss = evaluate(model, loaders['crop'], classes, device, 'epoch_' + str(epoch), save=False)
        row = {'epoch': epoch, 'train_smoothed_loss': loss_sum / seen, 'val_loss': val_loss, 'val_macro_f1': score}
        history.append(row)
        with (OUTPUT / 'history.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row); writer.writeheader(); writer.writerows(history)
        print(row, flush=True)
        if score > best:
            best = score; bad = 0
            torch.save({'architecture': 'resnet18', 'transform': 'letterbox384-imagenet-v1', 'model': model.state_dict(),
                        'class_to_idx': mapping, 'epoch': epoch, 'config': config}, OUTPUT / 'best.pt')
        else: bad += 1
        scheduler.step()
        if bad >= PATIENCE:
            print('Early stopping', flush=True); break
    selected = torch.load(OUTPUT / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(selected['model'])
    evaluate(model, loaders['crop'], classes, device, 'finetuned_crop')
    evaluate(model, loaders['whole'], classes, device, 'finetuned_whole')
    print('Complete: weak validation only; test untouched.', flush=True)


if __name__ == '__main__': main()
