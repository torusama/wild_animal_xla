"""Candidate acceptance audit. Diagnostic and external cases are never trained on."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score, accuracy_score
import torch
from torch.utils.data import DataLoader, Dataset
from wildtrack.classification.model import Predictor
from wildtrack.classification.detection import ScenePredictor, AnimalDetector, annotate_detections

ROOT=Path(__file__).resolve().parents[1]


class Items(Dataset):
    # Khởi tạo dữ liệu và cấu hình cho đối tượng.
    def __init__(self,items,predictor):self.items=items;self.predictor=predictor
    # Trả số mẫu của dataset.
    def __len__(self):return len(self.items)
    # Đọc một mẫu và trả tensor cùng nhãn tương ứng.
    def __getitem__(self,index):
        p,label=self.items[index]
        with Image.open(p) as im:x=self.predictor.transform(im.convert('RGB'))
        return x,label


# Chạy dự đoán cho danh sách ảnh và gom kết quả.
def batch_predictions(model,items):
    pred=[];truth=[];conf=[]
    with torch.inference_mode():
        for x,y in DataLoader(Items(items,model),batch_size=32):
            q=model.model(x.to(model.device)).softmax(1);pred.extend(q.argmax(1).cpu().tolist());conf.extend(q.max(1).values.cpu().tolist());truth.extend(y.tolist())
    return truth,pred,conf


# Đánh giá phân lớp và khả năng trả Unknown.
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('checkpoint',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--detector-weights',type=Path,default=ROOT/'models/detection/MDV6-yolov10-c.pt');args=parser.parse_args()
    torch.set_num_threads(4);out=args.output;out.mkdir(parents=True,exist_ok=True)
    models={'baseline':Predictor(ROOT/'data/kaggle_context_20261126/baseline.pt',device='cpu'),'candidate':Predictor(args.checkpoint,device='cpu')}
    if models['candidate'].mapping.get('unknown')!=18:raise ValueError('Expected learned Unknown at index 18')
    manifest=json.loads((ROOT/'data/openimages_context_20261126/manifest.json').read_text())
    val=[r for r in manifest if r['split']=='val'];report={'models':{},'limits':'AI-reviewed pilot; known validation reused for selection. The 24 unknown diagnostic crops and external saved frames are development diagnostics repeatedly used for acceptance and subsequent design decisions, not an independent final test. Their source IDs are excluded from training.'}
    negative=json.loads((ROOT/'data/kaggle_open_set_20261126/unknown_manifest.json').read_text())
    outside=json.loads((ROOT/'data/outside_species_review_20261126/review_decisions.json').read_text())
    diagnostic=[r for r in outside if r['decision']=='accept' and r['split']=='diagnostic']
    review=json.loads((ROOT/'data/detector_crop_review_20261126/review_decisions.json').read_text())
    for name,p in models.items():
        items=[(ROOT/'data/openimages_context_20261126'/r['tight_path'],p.mapping[r['class_slug']]) for r in val]
        t,y,c=batch_predictions(p,items)
        m=dict(known_n=len(t),known_accuracy=accuracy_score(t,y),known_macro_f1=f1_score(t,y,labels=list(range(18)),average='macro',zero_division=0),known_rejected=sum(v==18 for v in y)/len(y),known_high_confidence_errors=sum(a!=b and q>=.8 for a,b,q in zip(t,y,c)))
        fresh_path=ROOT/'data/fresh_known_audit_20261126/review_decisions.json'
        if fresh_path.exists():
            fresh=[r for r in json.loads(fresh_path.read_text()) if r['decision']=='accept']
            items=[(ROOT/r['path'],p.mapping[r['class_slug']]) for r in fresh]
            t,y,c=batch_predictions(p,items)
            m['fresh_known']=dict(n=len(t),accuracy=accuracy_score(t,y),macro_f1=f1_score(t,y,labels=sorted(set(t)),average='macro',zero_division=0),class_coverage=len(set(t)),rejected=sum(v==18 for v in y),high_confidence_errors=sum(a!=b and q>=.8 for a,b,q in zip(t,y,c)))
            (out/f'fresh_known_{name}.json').write_text(json.dumps([dict(r,predicted=p.classes[q],confidence=conf) for r,q,conf in zip(fresh,y,c)],indent=2))
        for kind in ('outside','background'):
            group=[r for r in negative if r['split']=='val' and r['source_kind']==kind];items=[]
            for r in group:
                # Files retained locally in original reviewed source directories.
                base=ROOT/('data/outside_species_review_20261126' if kind=='outside' else 'data/background_review_20261126')
                original=base/'images'/'val'/(r['id']+'.jpg')
                items.append((original,18))
            _,y,_=batch_predictions(p,items);m[kind]=dict(n=len(y),rejected=sum(v==18 for v in y),recall=sum(v==18 for v in y)/len(y))
        items=[(ROOT/'data/outside_species_review_20261126'/r['path'],18) for r in diagnostic]
        _,y,c=batch_predictions(p,items);m['diagnostic']=dict(n=len(y),rejected=sum(v==18 for v in y),recall=sum(v==18 for v in y)/len(y),high_confidence_wrong=sum(v!=18 and q>=.8 for v,q in zip(y,c)))
        diverse_path=ROOT/'data/diverse_unknown_review_20261126/review_decisions.json'
        if diverse_path.exists():
            diverse=[r for r in json.loads(diverse_path.read_text(encoding='utf-8')) if r['split']=='val' and r['decision']=='accept']
            items=[(diverse_path.parent/r['path'],18) for r in diverse]
            _,y,_=batch_predictions(p,items)
            m['diverse_unknown']=dict(n=len(y),rejected=sum(v==18 for v in y),recall=sum(v==18 for v in y)/len(y))
        detector_rows=[r for r in review if r['split']=='val' and r['decision']=='accept']
        items=[(ROOT/'data/detector_crop_review_20261126'/r['path'],p.mapping[r['class_slug']]) for r in detector_rows]
        t,y,_=batch_predictions(p,items);m['detector_crops']=dict(n=len(t),accuracy=accuracy_score(t,y),macro_f1=f1_score(t,y,labels=list(range(18)),average='macro',zero_division=0))
        report['models'][name]=m;print(name,json.dumps(m),flush=True)
        (out/'metrics.json').write_text(json.dumps(report,indent=2))
    detector=AnimalDetector(args.detector_weights)
    paths=[('multi_animal',Path('D:/SL-dong-vat-set-2130-1696935074.jpg'))]+[(f'giraffe_{i}',ROOT/f'results/giraffe_live_audit_20261126/frame_{i}_original_image.jpg') for i in range(1,5)]+[('empty_zoo',ROOT/'results/scene_pipeline_20261126/latest_original_image.jpg')]
    external=[]
    for case,path in paths:
        im=np.array(Image.open(path).convert('RGB'));boxes=detector.detect(im);r={'case':case}
        for name,p in models.items():
            result=ScenePredictor(p,detector).predict_with_proposals(im,boxes);r[name]=result
            Image.fromarray(annotate_detections(im,result)).save(out/f'{case}_{name}.jpg')
        external.append(r);print(case,[(n,r[n]['class_name']) for n in models],flush=True)
    (out/'external.json').write_text(json.dumps(external,indent=2),encoding='utf-8')
    b=report['models']['baseline'];c=report['models']['candidate']
    checks=dict(known_f1_preserved=c['known_macro_f1']>=b['known_macro_f1']-.01,
                detector_f1_preserved=c['detector_crops']['macro_f1']>=b['detector_crops']['macro_f1']-.02,
                unknown_validation=min(c[k]['recall'] for k in ('outside','background'))>=.7,
                unknown_diagnostic=c['diagnostic']['recall']>=.6,
                known_rejection_limited=c['known_rejected']<=.05,
                external_giraffes=all(r['candidate']['class_name']=='giraffe' for r in external if r['case'].startswith('giraffe_')),
                multi_animal_label_present=all(r['candidate']['class_name'] in {'giraffe','antelope','tiger','lion','cheetah'} for r in external if r['case']=='multi_animal'),
                empty_scene_rejected=all(r['candidate']['status']!='classified' for r in external if r['case']=='empty_zoo'))
    if 'diverse_unknown' in c:checks['diverse_unknown_validation']=c['diverse_unknown']['recall']>=.7
    if 'fresh_known' in c:checks['fresh_known_accuracy_preserved']=c['fresh_known']['accuracy']>=b['fresh_known']['accuracy']-.03
    report.update(checks=checks,promotion_eligible=all(checks.values()))
    (out/'metrics.json').write_text(json.dumps(report,indent=2));print('CHECKS',checks,flush=True)


if __name__=='__main__':main()
