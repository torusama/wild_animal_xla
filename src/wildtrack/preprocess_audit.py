"""Check downloaded files and report duplicates without deciding ground truth."""
import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm


# Kiểm tra hash, kích thước và khả năng đọc ảnh.
def verify(item):
    path, expected = item
    try:
        h=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
        if h.hexdigest()!=expected: return 'sha256_mismatch'
        with Image.open(path) as im:
            if im.format!='JPEG': return 'not_jpeg'
            if im.mode!='RGB': return 'not_rgb'
            if min(im.size)<128: return 'too_small'
            if max(im.size)>512: return 'too_large'
            im.load()
        return 'ok'
    except FileNotFoundError: return 'missing'
    except (OSError,ValueError,UnidentifiedImageError,Image.DecompressionBombError): return 'decode_error'


# Kiểm tra file ảnh, hash và các mẫu có dấu hiệu trùng.
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--workers',type=int,default=4,choices=range(1,9))
    args=parser.parse_args();root=args.root.resolve()
    man=root/'data/manifests';stage=(root/'data/staging').resolve();out=root/'results/dataset'
    out.mkdir(parents=True,exist_ok=True)
    plan=pd.read_csv(man/'download_plan.csv',dtype={'id':str,'camera':str,'seq':str,'group_id':str},keep_default_na=False)
    review=pd.read_csv(man/'review.csv',dtype={'id':str,'sha256':str,'raw_sha256':str,'dhash':str},keep_default_na=False)
    if plan.id.duplicated().any() or review.id.duplicated().any(): raise ValueError('Duplicate IDs in plan/review')
    data=plan.merge(review[['id','sha256','raw_sha256','dhash','decision']],on='id',how='left',validate='one_to_one').fillna('')
    paths=[]
    for row in data.itertuples():
        path=(stage/row.local_name).resolve()
        if path.parent!=stage: raise ValueError('Unsafe staging path')
        paths.append((path,row.sha256))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        data['file_status']=list(tqdm(pool.map(verify,paths),total=len(paths),desc='Verify downloaded files'))
    for key in ['raw_sha256','sha256','dhash']:
        data[key+'_duplicate']=data[key].ne('') & data[key].duplicated(keep=False)
    dup=data[data[['raw_sha256_duplicate','sha256_duplicate','dhash_duplicate']].any(axis=1)]
    dup[['id','class_slug','split','camera','seq','sha256','raw_sha256','dhash','raw_sha256_duplicate','sha256_duplicate','dhash_duplicate']].to_csv(out/'duplicate_candidates.csv',index=False)
    data[data.file_status!='ok'][['id','class_slug','split','local_name','file_status']].to_csv(out/'file_issues.csv',index=False)
    counts=data.groupby(['class_slug','split','file_status']).size().rename('images').reset_index()
    counts.to_csv(out/'preprocess_counts.csv',index=False)
    good=data[data.file_status=='ok']
    summary={'planned':len(plan),'review_rows':len(review),'file_status':dict(Counter(data.file_status)),
             'review_decisions':dict(Counter(data.decision)),'classes':int(data.class_slug.nunique()),
             'camera_overlap':int((data.groupby('camera').split.nunique()>1).sum()),
             'sequence_overlap':int((data.groupby('group_id').split.nunique()>1).sum()),
             'duplicate_candidate_rows':len(dup),'duplicate_rows_by_key':{k:int(data[k+'_duplicate'].sum()) for k in ['raw_sha256','sha256','dhash']},
             'good_split_counts':good.split.value_counts().to_dict(),
             'note':'Duplicate hashes are candidates for review; exact dHash equality is not a complete near-duplicate detector. No labels were accepted automatically.'}
    (out/'preprocess_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
