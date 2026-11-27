"""Package reviewed data and source for a private Kaggle GPU job."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import pandas as pd


# Tính SHA256 để kiểm tra nội dung file.
def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


# Chuẩn bị gói dữ liệu và mã train để đưa lên Kaggle.
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--owner',required=True)
    parser.add_argument('--slug',default='wildtrack-reviewed-training')
    args=parser.parse_args();root=args.root.resolve();output=args.output.resolve()
    required=['configs/classes.json','data/manifests/final_manifest.csv','data/manifests/review.csv','results/dataset/final_summary.json']
    if not all((root/p).is_file() for p in required):
        raise RuntimeError('Dataset is not finalized; review labels and finalize before packaging.')
    if output.exists(): raise FileExistsError('Output already exists; choose a fresh path.')
    mapping=json.loads((root/'configs/classes.json').read_text(encoding='utf-8'))['class_to_idx']
    summary=json.loads((root/'results/dataset/final_summary.json').read_text(encoding='utf-8'))
    if summary.get('review')!='manual accept only': raise ValueError('Final summary is not manually reviewed.')
    manifest=pd.read_csv(root/'data/manifests/final_manifest.csv',dtype={'id':str,'camera':str,'group_id':str,'raw_sha256':str,'sha256':str,'dhash':str},keep_default_na=False)
    review=pd.read_csv(root/'data/manifests/review.csv',dtype={'id':str,'sha256':str},keep_default_na=False)
    if manifest.empty or manifest.id.duplicated().any() or review.id.duplicated().any():raise ValueError('Empty or duplicate manifest/review')
    if int(summary['images']) != len(manifest) or int(summary['classes']) != len(mapping):raise ValueError('Summary does not match manifest or mapping')
    if manifest.groupby('camera').split.nunique().max()!=1 or manifest.groupby('group_id').split.nunique().max()!=1:raise ValueError('Camera or sequence leakage')
    for key in ('raw_sha256','sha256','dhash'):
        if manifest[key].eq('').any() or manifest[key].duplicated().any():raise ValueError('Duplicate or missing '+key)
    if set(manifest.class_slug)!=set(mapping) or set(manifest.split)!={'train','val','test'}:raise ValueError('Split or class mapping mismatch')
    coverage=pd.crosstab(manifest.class_slug,manifest.split)
    if (coverage==0).any().any():raise ValueError('Every split must include every class')
    for row in manifest.itertuples():
        parts=Path(row.relative_path).parts
        if len(parts)!=3 or parts[0]!=row.split or parts[1]!=row.class_slug:
            raise ValueError('Manifest path does not match split/class: '+row.id)
    if not manifest.apply(lambda row: mapping[row.class_slug]==row.class_index,axis=1).all():raise ValueError('Class index mismatch')
    accepted=review[review.decision.str.strip().str.lower()=='accept'][['id','sha256']]
    if len(manifest.merge(accepted,on=['id','sha256'],validate='one_to_one'))!=len(manifest):raise ValueError('Some images lack matching manual acceptance')
    output.mkdir(parents=True);dataset=output/'dataset';kernel=output/'kernel';dataset.mkdir();kernel.mkdir()
    archive=dataset/'wildtrack-reviewed-bundle.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for row in manifest.itertuples():
            file=(root/'data/processed'/row.relative_path).resolve()
            if not file.is_relative_to((root/'data/processed').resolve()) or not file.is_file() or sha256(file)!=row.sha256:
                raise ValueError('Missing or changed image: '+row.id)
            z.write(file,'data/processed/'+row.relative_path)
        for rel in ['configs/classes.json','data/manifests/final_manifest.csv','results/dataset/final_summary.json','docs/dataset_sources/sources.json','docs/dataset_sources/license.html']:
            z.write(root/rel,rel)
        for file in (root/'src/wildtrack').rglob('*.py'):
            z.write(file,file.relative_to(root).as_posix())
    description=('Individually reviewed wildlife image subset from Snapshot Safari 2024 Expansion; images resized to JPEG, camera-disjoint splits, lion source labels merged. Review provenance, including AI visual review, is recorded in the final dataset summary. '
                 'Original source https://lila.science/datasets/snapshot-safari-2024-expansion/ . '
                 'CDLA Permissive 1.0 https://cdla.io/permissive-1-0/ . Attribution and change notices are in the archive.')
    (dataset/'dataset-metadata.json').write_text(json.dumps({'title':'WildTrack Reviewed Training','id':f'{args.owner}/{args.slug}','licenses':[{'name':'CDLA-Permissive-1.0'}],'description':description},indent=2),encoding='utf-8')
    shutil.copy2(Path(__file__).with_name('train_kaggle.py'),kernel/'train_kaggle.py')
    meta={'id':f'{args.owner}/wildtrack-resnet18-reviewed','title':'WildTrack ResNet18 Reviewed','code_file':'train_kaggle.py','language':'python','kernel_type':'script','is_private':True,'enable_gpu':True,'enable_internet':True,'dataset_sources':[f'{args.owner}/{args.slug}'],'competition_sources':[],'kernel_sources':[]}
    (kernel/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('Prepared:',output,'\nArchive SHA256:',sha256(archive))
    print('Upload private dataset:',f'kaggle datasets create -p "{dataset}"')
    print('Then submit GPU job:',f'kaggle kernels push -p "{kernel}" --accelerator NvidiaTeslaT4')


if __name__=='__main__': main()
