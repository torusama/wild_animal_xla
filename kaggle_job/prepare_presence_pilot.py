"""Create a separate, explicitly weak-label training pilot and untouched review samples."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pandas as pd


# Tính mã băm của file phục vụ kiểm tra dữ liệu.
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


# Chọn mẫu theo lớp, split và điều kiện kiểm tra.
def select(root, seed=42):
    review=pd.read_csv(root/'data/manifests/review.csv',dtype={'id':str,'sha256':str,'raw_sha256':str,'dhash':str,'camera':str,'seq':str,'group_id':str},keep_default_na=False)
    scores=pd.read_csv(root/'results/dataset/precomputed_presence_audit.csv',dtype={'id':str},keep_default_na=False)
    if review.id.duplicated().any() or scores.id.duplicated().any():raise ValueError('Duplicate IDs')
    data=review.merge(scores[['id','md_source','md_animal_max','md_other_max','md_error','md_detections_present']],on='id',validate='one_to_one')
    if len(data)!=len(review) or data.md_source.eq('').any() or data.md_error.ne('').any() or not data.md_detections_present.all():raise ValueError('Missing detector results')
    for key in ('sha256','raw_sha256','dhash','camera','group_id'):
        if data[key].eq('').any():raise ValueError('Missing '+key)
    if data.groupby('camera').split.nunique().max()!=1 or data.groupby('group_id').split.nunique().max()!=1:raise ValueError('Existing camera/sequence leakage')
    classes=sorted(data.class_slug.unique())
    if len(classes)!=31 or set(data.split)!={'train','val','test'}:raise ValueError('Unexpected plan')
    seen={k:set() for k in ('sha256','raw_sha256','dhash')}
    protected_test={k:set(data.loc[data.split=='test',k]) for k in seen}
    # Loại các mẫu trùng định danh hoặc nguồn ảnh.
    def unique(row):return all(getattr(row,k) not in seen[k] for k in seen)
    # Ghi lại định danh đã dùng để tránh chọn trùng.
    def remember(row):
        for k in seen:seen[k].add(getattr(row,k))
    chosen=[];rng=np.random.default_rng(seed)
    # Fix a random, stratified review sample BEFORE considering detector scores.
    # Reserve test first, then validation; nothing is silently discarded from the sample.
    for split in ('test','val'):
        for name in classes:
            group=data[(data.split==split)&(data.class_slug==name)].sort_values('id')
            order=rng.permutation(len(group));count=0
            for row in group.iloc[order].itertuples(index=False):
                if not unique(row) or (split=='val' and any(getattr(row,k) in protected_test[k] for k in seen)):continue
                remember(row);chosen.append((row.id,'review_sample'));count+=1
                if count==20:break
            if count!=20:raise ValueError(f'Insufficient distinct review sample: {split}/{name} ({count})')
    # Reserve unfiltered weak validation for PILOT early stopping; reviewed sample is independent.
    for name in classes:
        group=data[(data.split=='val')&(data.class_slug==name)&(data.decision!='reject')].sort_values('id')
        count=0
        for row in group.iloc[rng.permutation(len(group))].itertuples(index=False):
            if not unique(row) or any(getattr(row,k) in protected_test[k] for k in seen):continue
            remember(row);chosen.append((row.id,'weak_val'));count+=1
            if count==100:break
        if count!=100:raise ValueError(f'Insufficient weak validation: {name} ({count})')
    # Apply presence score only to training; preserve label and record both scores.
    allowed=((data.class_slug!='background')&(data.md_animal_max>=.2))|((data.class_slug=='background')&(data.md_animal_max<.2))
    eligible=data[(data.split=='train')&(data.decision!='reject')&allowed&(data.md_other_max<.2)].copy()
    # Protect all validation/test candidate hashes, not only the 20-image samples.
    for k in seen:seen[k].update(data.loc[data.split.isin(['val','test']),k])
    for name in classes:
        group=eligible[eligible.class_slug==name].sort_values(['candidate_order','id'])
        count=0
        for row in group.itertuples(index=False):
            if not unique(row):continue
            remember(row);chosen.append((row.id,'weak_train'));count+=1
            if count==800:break
        if count!=800:raise ValueError(f'Insufficient filtered training candidates: {name} ({count}/800)')
    roles=pd.DataFrame(chosen,columns=['id','pilot_role'])
    result=data.merge(roles,on='id',validate='one_to_one')
    result['class_index']=result.class_slug.map({name:i for i,name in enumerate(classes)})
    result['relative_path']=result.apply(lambda r:f"{r.split}/{r.class_slug}/{r.local_name}",axis=1)
    assert len(result)==31*(800+100+40)
    assert not any(result[k].duplicated().any() for k in seen)
    assert (result.groupby('camera').split.nunique()==1).all()
    return result, classes, data


# Chuẩn bị dữ liệu thử nghiệm hiện diện động vật cũ.
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--owner',required=True)
    p.add_argument('--slug',required=True)
    args=p.parse_args();root=args.root.resolve();output=args.output.resolve()
    if output.exists():raise FileExistsError('Output already exists; preserve prior pilot')
    selected,classes,all_data=select(root)
    output.mkdir(parents=True);dataset=output/'dataset';kernel=output/'kernel';dataset.mkdir();kernel.mkdir()
    sample=selected[selected.pilot_role=='review_sample'].copy()
    sample.to_csv(output/'fixed_review_sample.csv',index=False)
    pilot=selected[selected.pilot_role.isin(['weak_train','weak_val'])].copy()
    pilot.to_csv(output/'pilot_manifest.csv',index=False)
    inventory=all_data[['id','split','class_slug','md_source','md_animal_max','md_other_max','decision']].copy()
    inventory['pilot_role']=inventory.id.map(dict(zip(selected.id,selected.pilot_role))).fillna('not_selected')
    inventory.to_csv(output/'presence_selection.csv',index=False)
    mapping={name:i for i,name in enumerate(classes)}
    metadata={'label_quality':'weak_sequence_labels','presence_filter':'train only: animal >= 0.2 for animal labels, animal < 0.2 for background, person/vehicle < 0.2','holdout_review_sample':'fixed random stratified independently of detector scores, 20 per class per validation/test','selection_seed':42,'official_metrics':False,'counts':pilot.pilot_role.value_counts().to_dict(),'source':'Snapshot Safari 2024 Expansion / LILA; MegaDetector precomputed RDE v5a and v1000-redwood','license':'CDLA-Permissive-1.0'}
    (output/'pilot_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    archive=dataset/'wildtrack-presence-pilot.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for i,row in enumerate(pilot.itertuples(index=False),1):
            file=(root/'data/staging'/row.local_name).resolve()
            if file.parent!=(root/'data/staging').resolve() or not file.is_file() or digest(file)!=row.sha256:raise ValueError('Missing/changed file: '+row.id)
            z.write(file,'data/processed/'+row.relative_path)
            if i%2000==0:print(f'Packed {i}/{len(pilot)}',flush=True)
        z.writestr('configs/classes.json',json.dumps({'class_to_idx':mapping},indent=2))
        z.write(output/'pilot_manifest.csv','data/manifests/pilot_manifest.csv')
        z.write(output/'pilot_metadata.json','results/dataset/pilot_metadata.json')
        for rel in ('docs/dataset_sources/sources.json','docs/dataset_sources/license.html'):z.write(root/rel,rel)
        for file in (root/'src/wildtrack/classification').glob('*.py'):z.write(file,file.relative_to(root).as_posix())
        z.write(root/'src/wildtrack/__init__.py','src/wildtrack/__init__.py')
    desc='Weak-label provisional training subset from Snapshot Safari 2024 Expansion. Camera-disjoint splits; source sequence labels may be inaccurate per frame. MegaDetector precomputed presence used to filter train only. Independent review samples are withheld. No test metrics. Source https://lila.science/datasets/snapshot-safari-2024-expansion/ License CDLA Permissive 1.0 https://cdla.io/permissive-1-0/ .'
    (dataset/'dataset-metadata.json').write_text(json.dumps({'title':'WildTrack Presence Pilot','id':f'{args.owner}/{args.slug}','licenses':[{'name':'CDLA-Permissive-1.0'}],'description':desc},indent=2),encoding='utf-8')
    shutil.copy2(Path(__file__).with_name('train_presence_pilot.py'),kernel/'train_presence_pilot.py')
    meta={'id':f'{args.owner}/wildtrack-presence-pilot-20261124','title':'WildTrack Presence Pilot 20261124','code_file':'train_presence_pilot.py','language':'python','kernel_type':'script','is_private':True,'enable_gpu':True,'enable_internet':True,'dataset_sources':[f'{args.owner}/{args.slug}'],'competition_sources':[],'kernel_sources':[]}
    (kernel/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('Prepared pilot:',len(pilot),'review sample:',len(sample),'archive bytes:',archive.stat().st_size,flush=True)


if __name__=='__main__':main()
