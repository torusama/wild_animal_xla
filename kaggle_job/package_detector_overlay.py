"""Package only explicitly reviewed real detector crops, preserving hashes/splits."""
import collections
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]


# Đóng gói các crop detector đã được chấp nhận.
def main():
    source=ROOT/'data/detector_crop_review_20261126'
    decisions=json.loads((source/'review_decisions.json').read_text())
    if not decisions or any(r['decision'] not in ('accept','reject','reject_geometry') for r in decisions):
        raise ValueError('Finish every detector crop review before packaging')
    original=json.loads((ROOT/'data/openimages_context_20261126/manifest.json').read_text())
    by_key={(r['id'],r['class_slug']):r for r in original}
    accepted=[r for r in decisions if r['decision']=='accept']
    if not all(any(r['split']==s for r in accepted) for s in ('train','val')):raise ValueError('Both reviewed splits required')
    out=ROOT/'data/kaggle_detector_adaptation_20261126'
    if out.exists():raise FileExistsError(out)
    (out/'dataset').mkdir(parents=True);(out/'kernel').mkdir()
    with zipfile.ZipFile(out/'dataset/detector_overlay.zip','w',zipfile.ZIP_STORED) as z:
        seen=set()
        for r in accepted:
            key=(r['id'],r['class_slug']);base=by_key[key]
            if key in seen or r['split']!=base['split'] or r['source_raw_sha256']!=base['raw_sha256']:raise ValueError('Invalid source/split')
            seen.add(key)
            p=(source/r['path']).resolve()
            if not p.is_relative_to(source.resolve()) or not r['reviewer'] or hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Invalid crop review/hash')
            z.write(p,r['path'])
        z.writestr('detector_overlay.json',json.dumps(accepted,indent=2))
        z.writestr('all_decisions.json',json.dumps(decisions,indent=2))
    slug='wildtrack-detector-crops-20261126'
    (out/'dataset/dataset-metadata.json').write_text(json.dumps({'id':'vtan2405/'+slug,'title':'Wildtrack Reviewed Detector Crops','licenses':[{'name':'other'}],'description':'Private detector crops from AI-reviewed pilot IDs; per-image attribution and re-review decisions included. No test. Validation reused, not independent expert verified.'},indent=2))
    script=ROOT/'kaggle_job/train_detector_crops.py';shutil.copy2(script,out/'kernel'/script.name)
    (out/'kernel/kernel-metadata.json').write_text(json.dumps({'id':'vtan2405/wildtrack-detector-crop-adaptation','title':'Wildtrack Detector Crop Adaptation','code_file':script.name,'language':'python','kernel_type':'script','is_private':True,'enable_gpu':True,'enable_internet':False,'dataset_sources':['vtan2405/wild-animals-18-context-20261126','vtan2405/'+slug],'kernel_sources':[],'competition_sources':[]},indent=2))
    report={'counts':dict(collections.Counter(r['split'] for r in accepted)),'source_counts':dict(collections.Counter(r['split'] for r in decisions)),
            'review':'Codex visual review of actual detector crop; not independent expert verification','test_used':False,
            'limitation':'Source validation previously reused for model selection. Detector misses and geometry rejects are excluded from crop-classifier metrics; they remain failures for end-to-end detection.',
            'source_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),'overlay_sha256':hashlib.sha256((out/'dataset/detector_overlay.zip').read_bytes()).hexdigest()}
    (out/'submission.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
