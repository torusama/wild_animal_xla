"""Build source and selected-model dataset backups without deleting working data.

Dataset ZIP extracts into the project root. The source ZIP deliberately excludes
Git history, virtualenvs, personal analysis history and experimental datasets.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


# Tính mã băm của file phục vụ kiểm tra dữ liệu.
def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Backup:
    # Mở gói ZIP và tạo chỉ mục kiểm tra từng file.
    def __init__(self, path):
        self.archive = zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=5)
        self.entries = {}

    # Thêm file vào backup và ghi lại SHA256.
    def add(self, path, name=None, expected=None):
        path = path.resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(f'Backup input outside project: {path}')
        name = name or path.relative_to(ROOT).as_posix()
        sha = digest(path)
        if expected and sha != expected:
            raise ValueError(f'Hash mismatch: {path}')
        if name in self.entries:
            if self.entries[name]['sha256'] != sha:
                raise ValueError(f'Conflicting archive member: {name}')
            return
        self.archive.write(path, name)
        self.entries[name] = dict(sha256=sha, bytes=path.stat().st_size)

    # Thêm nội dung trực tiếp vào gói backup và lưu hash.
    def raw(self, name, content):
        if isinstance(content, str): content = content.encode('utf-8')
        sha = hashlib.sha256(content).hexdigest()
        if name in self.entries:
            if self.entries[name]['sha256'] != sha: raise ValueError(f'Conflicting member: {name}')
            return
        self.archive.writestr(name, content)
        self.entries[name] = dict(sha256=sha, bytes=len(content))

    # Ghi chỉ mục file rồi đóng gói ZIP.
    def finish(self, info):
        self.archive.writestr('BACKUP_INDEX.json', json.dumps(dict(info=info, files=self.entries), ensure_ascii=False, indent=2))
        self.archive.close()


# Đọc file JSON theo đường dẫn trong project.
def read(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))


# Đóng gói dữ liệu train và calibration của model hiện tại.
def dataset_backup(output):
    backup = Backup(output)
    context = 'data/openimages_context_20261126'
    rows = read(context + '/manifest.json')
    # Actual tight/context views used by the final ConvNeXt training job.
    for path in (ROOT/context).glob('*.json'): backup.add(path)
    for row in rows:
        backup.add(ROOT/context/row['tight_path'], expected=row['sha256'])
        backup.add(ROOT/context/row['context_path'], expected=row['context_sha256'])
    # Keep original full images for crop reconstruction and scene evaluation.
    with (ROOT/'data/openimages_18_candidate_normalized_20261126/inventory.csv').open(encoding='utf-8', newline='') as stream:
        inventory = {(r['ImageID'], r['class_name'].lower()):r for r in csv.DictReader(stream)}
    for row in rows:
        source = inventory[row['id'], row['class_slug']]
        backup.add(ROOT/'data/openimages_18_animals_v7'/source['image_path'], expected=row['raw_sha256'])
    for folder in ('data/openimages_18_animals_v7', 'data/openimages_18_candidate_normalized_20261126'):
        for path in (ROOT/folder).iterdir():
            if path.suffix in ('.json', '.csv'): backup.add(path)
    detector = 'data/detector_crop_review_20261126'
    decisions = read(detector + '/review_decisions.json')
    for path in (ROOT/detector).glob('*.json'): backup.add(path)
    for row in decisions:
        if row.get('path'):
            backup.add(ROOT/detector/row['path'], expected=row['sha256'])
    # Retain review evidence and the images referenced by calibration scripts.
    for folder in ('outside_species_review_20261126', 'diverse_unknown_review_20261126'):
        base = ROOT/'data'/folder
        for path in base.glob('*.json'): backup.add(path)
        for row in read(f'data/{folder}/review_decisions.json'):
            if row.get('decision') == 'accept': backup.add(base/row['path'], expected=row['sha256'])
    background = ROOT/'data/background_review_20261126'
    for path in background.rglob('*'):
        if path.is_file() and (path.suffix == '.json' or 'images' in path.parts): backup.add(path)
    # Original training manifests use these archive-relative paths. Expand them
    # into the backup, so both the training and calibration scripts can run.
    packages = [
        ('data/kaggle_context_20261126/dataset/context_bundle.zip', context, {'baseline.pt'}),
        ('data/kaggle_detector_adaptation_20261126/dataset/detector_overlay.zip', detector, {'detector_overlay.json','all_decisions.json'}),
        ('data/kaggle_open_set_20261126/dataset/unknown_reviewed.zip', 'data/kaggle_open_set_20261126', None),
        ('data/kaggle_diverse_unknown_20261126/dataset/diverse_unknown.zip', 'data/kaggle_diverse_unknown_20261126', None),
    ]
    for relative, destination, members in packages:
        with zipfile.ZipFile(ROOT/relative) as source:
            for member in source.namelist():
                if member.endswith('/') or (members is not None and member not in members): continue
                if member.startswith('/') or '..' in Path(member).parts: raise ValueError('Invalid package member')
                backup.raw(destination + '/' + member, source.read(member))
    for path in (ROOT/'docs/dataset_sources').iterdir():
        if path.is_file(): backup.add(path)
    training = Counter()
    excluded = {(r['id'],r['class_slug']) for r in decisions if r.get('exclude_source_from_train')}
    for row in rows:
        if (row['id'],row['class_slug']) not in excluded:
            training[f"{row['split']}:known_tight"] += 1
            if row['split'] == 'train': training['train:known_context'] += 1
    training.update(f"{r['split']}:known_detector" for r in decisions if r['decision']=='accept')
    for folder, filename in [('kaggle_open_set_20261126','unknown_manifest.json'),('kaggle_diverse_unknown_20261126','diverse_unknown_manifest.json')]:
        training.update(f"{r['split']}:unknown" for r in read('data/'+folder+'/'+filename))
    info = dict(scope='Selected ConvNeXt model training and validation data',
                known_source_splits=dict(Counter(r['split'] for r in rows)), training_views=dict(training),
                independent_test=False, review='Existing AI visual review; not expert-verified',
                limits='Validation reused for model/threshold selection. Tight/context views share source IDs and must stay in the same split. Source URLs, authors and licenses are in the manifests. Historical baseline.pt is included only because the training script validates its mapping/provenance; the app serves wildtrack-vision.pt.',
                restore='Extract data/ and docs/ into source/wild_animal_xla. Check BACKUP_INDEX.json SHA256 values before use.')
    backup.raw('DATASET_README.txt', json.dumps(info, ensure_ascii=False, indent=2))
    backup.finish(info)


CHECKLIST = r'''LAB03 - 24127318 - CHECKLIST TRUOC KHI NOP
Source ZIP nay chua phai bai nop hoan chinh neu chua them bao cao.

1. Giai nen va doi ten thu muc ngoai thanh 24127318_p03.
2. Them vao doc/:
   - 24127318_report_p03.pdf
   - Nguon bao cao .docx/.odt hoac .tex va hinh phu thuoc.
3. Bao cao can bang tu cham 0-100%, danh sach ham/chuc nang kem anh,
   so do kien truc, confusion matrix, phan tich Binary vs Multi-class:
   loss, gradient/cap nhat trong so, do phuc tap; thi nghiem filter + AI.
4. Tai 24127318_dataset_backup.zip len Google Drive, bat quyen xem cong khai,
   dien link vao bao cao. ZIP nay chua nhan train/val, anh goc, crop, nguon,
   giay phep va SHA256; khong co tap test doc lap.
5. Tai demo MP4 trong 24127318_demo.zip len Drive/YouTube, dien link cong khai.
6. Mo source/wild_animal_xla/README.vi.md de cai dependencies va chay app.
   Lan dau chay .\run.ps1 se tu tao moi truong, cai thu vien, tai hai weights
   va anh/video mau tu Kaggle public, kiem tra SHA256. Can Python 3.11+ va mang.
7. Xem kien truc, huan luyen va gioi han model trong README.vi.md.
8. Nen lai doc/ va source/ thanh 24127318_p03.zip sau khi bo sung bao cao/link.
   Kiem tra quyen truy cap va khong sua dataset/demo sau han nop theo de.
'''


# Đóng gói source nhẹ với cấu hình tự tải tài nguyên.
def source_backup(output):
    backup = Backup(output)
    prefix = 'source/wild_animal_xla/'
    for name in ('src','web','configs','kaggle_job','tests','tools','docs','models'):
        for path in (ROOT/name).rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts or path.suffix in ('.pyc','.part'): continue
            if name == 'models' and path.relative_to(ROOT/'models').as_posix() not in {
                'acceptance.json', 'model_report.json', 'scene_selection.json',
                'detection/MDV6-yolov10-e-1280.json'
            }: continue
            if name == 'web' and 'samples' in path.relative_to(ROOT).parts and path.suffix != '.json': continue
            if name == 'models' and any(part.startswith('.model-download-') for part in path.parts): continue
            if 'extra_download_parts' in path.parts: continue
            backup.add(path, prefix + path.relative_to(ROOT).as_posix())
    for path in ROOT.iterdir():
        if path.is_file() and (path.suffix in ('.md','.ps1','.txt') or path.name=='.gitignore'):
            backup.add(path, prefix+path.name)
    # Small, relevant evidence only; no old datasets, model trials or browser caches.
    for folder in ('filter_study','submission_review','convnext_calibration_20261126','convnext_end_to_end_20261126',
                   'convnext_calibrated_evaluation_20261126','convnext_runtime_audit_20261126'):
        for path in (ROOT/'results'/folder).rglob('*'):
            if path.is_file() and path.suffix in ('.json','.csv','.npz'):
                backup.add(path,prefix+path.relative_to(ROOT).as_posix())
    backup.raw('doc/24127318_CHECKLIST.txt', CHECKLIST)
    backup.finish(dict(scope='Source with automatic verified Kaggle model and sample download; report still required', model_download='configs/model_download.json', sample_download='configs/sample_download.json', excluded=['.git','.venv','data','model weights','sample media binaries','unrelated results','legacy Streamlit']))


# Tạo và kiểm tra các ZIP dùng để nộp bài.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT.parent/'submission')
    parser.add_argument('--source-only',action='store_true')
    parser.add_argument('--dataset-only',action='store_true')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    outputs=[]
    if not args.source_only:
        path=args.output/'24127318_dataset_backup.zip';dataset_backup(path);outputs.append(path)
        path=args.output/'24127318_demo.zip'
        with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as archive:
            for demo in (ROOT/'docs/images').glob('*.mp4'): archive.write(demo,demo.name)
            archive.writestr('README.txt','Existing UI demo recordings. Upload publicly and add links to the report. Check that the recording covers the final submitted UI.\n')
        outputs.append(path)
    if not args.dataset_only:
        path=args.output/'24127318_p03_source.zip';source_backup(path);outputs.append(path)
    for path in outputs:
        with zipfile.ZipFile(path) as archive:
            bad=archive.testzip()
            if bad:raise ValueError(f'Corrupt ZIP member: {bad}')
        (path.with_suffix(path.suffix+'.sha256')).write_text(digest(path)+'  '+path.name+'\n',encoding='ascii')
        print(f'{path.name}: {path.stat().st_size/1024**2:.1f} MiB; CRC verified',flush=True)


if __name__=='__main__':main()
