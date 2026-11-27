"""Build tight/context pairs for exactly the accepted pilot IDs; never consume test."""
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

from PIL import Image
from wildtrack.classification.detection import crop_bounds

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'data/openimages_context_20261126'


# Tạo tight crop và context view từ nguồn đã review.
def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    source = ROOT/'data/openimages_18_animals_v7'
    candidate = ROOT/'data/openimages_18_candidate_normalized_20261126'
    # Đọc bảng metadata CSV cần cho context crop.
    def read(path):
        with path.open(encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f))
    inventory = {(r['ImageID'],r['class_name'].lower()):r for r in read(candidate/'inventory.csv')}
    decisions = {(r['ImageID'],r['class_name'].lower()):r for r in read(ROOT/'results/dataset/openimages_review_20261126/review_decisions.csv')}
    old = ROOT/'data/kaggle_wild_animals_18_pilot_20261126/dataset/wild-animals-18-reviewed.zip'
    records = []
    with zipfile.ZipFile(old) as z:
        accepted = list(csv.DictReader(io.StringIO(z.read('data/manifests/final_manifest.csv').decode('utf-8'))))
        for field in ('id','sha256'):
            splits = collections.defaultdict(set)
            for r in accepted:
                splits[r[field]].add(r['split'])
            if any(len(s)>1 for s in splits.values()):
                raise ValueError('Cross-split '+field)
        OUTPUT.mkdir()
        (OUTPUT/'classes.json').write_bytes(z.read('configs/classes.json'))
        seen_raw = {}
        for i,r in enumerate(accepted):
            assert r['split'] in ('train','val')
            key = (r['id'],r['class_slug'])
            inv, decision = inventory[key], decisions[key]
            assert inv['status'] == 'candidate' and decision['decision'] == 'accept'
            assert decision['normalized_sha256'] == inv['normalized_sha256'] == r['sha256']
            assert inv['split'] == ('validation' if r['split']=='val' else 'train')
            raw = source/inv['image_path']
            content = raw.read_bytes()
            raw_sha = hashlib.sha256(content).hexdigest()
            assert raw_sha == inv['sha256']
            if raw_sha in seen_raw and seen_raw[raw_sha] != r['split']:
                raise ValueError('Cross-split raw image hash')
            seen_raw[raw_sha] = r['split']
            tight = z.read('data/processed/'+r['relative_path'])
            assert hashlib.sha256(tight).hexdigest() == r['sha256']
            target = OUTPUT/'tight'/r['relative_path']
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(tight)
            with Image.open(io.BytesIO(content)) as im:
                im = im.convert('RGB')
                box = [float(inv[k]) for k in ('XMin','YMin','XMax','YMax')]
                if not (0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1):
                    raise ValueError('Invalid annotation box')
                pixel_box = [box[0]*im.width,box[1]*im.height,box[2]*im.width,box[3]*im.height]
                bounds = crop_bounds(pixel_box, im.width, im.height, padding=.35)
                context = im.crop(bounds)
                context.thumbnail((640,640),Image.Resampling.LANCZOS)
                path = OUTPUT/'context'/r['relative_path']
                path.parent.mkdir(parents=True,exist_ok=True)
                context.save(path,quality=95)
                records.append(dict(r, raw_sha256=raw_sha, box=box,
                                    area_fraction=(box[2]-box[0])*(box[3]-box[1]),
                                    tight_path=target.relative_to(OUTPUT).as_posix(),
                                    context_path=path.relative_to(OUTPUT).as_posix(),
                                    context_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                    source_size=list(im.size),context_bounds=list(bounds)))
            if (i+1)%250==0: print('Prepared',i+1,flush=True)
    (OUTPUT/'manifest.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    counts=collections.Counter(r['split'] for r in records)
    summary=dict(counts=counts,review='same AI-accepted IDs and hashes as original pilot',
                 test_included=False,official_metrics=False,context_padding=.35,
                 notes=['Context views inherit a reviewed crop label; surrounding objects are not independently reviewed.',
                        'Views of one image stay in its original split; they are not independent new samples.',
                        'No artificial blank images are labelled as a species.',
                        'Validation is still Open Images, not an independent livestream benchmark.'])
    (OUTPUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    audit=ROOT/'results/live_model_audit_20261126'
    areas=sorted(r['area_fraction'] for r in records if r['split']=='train')
    (audit/'data_audit.json').write_text(json.dumps(dict(summary,classes=collections.Counter(r['class_slug'] for r in records),
        raw_object_area_median=areas[len(areas)//2],raw_object_area_under_4_percent=sum(a<=.04 for a in areas),
        recommendation='Train on paired tight/context crops, detect before classifying full scenes.'),indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__ == '__main__': main()
