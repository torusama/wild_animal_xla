"""Evaluate the saved best checkpoint once against the locked test split."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from .model import Predictor


# Đánh giá checkpoint trên tập test đã khóa.
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3])
    a=p.parse_args();root=a.root.resolve()
    predictor=Predictor(root/'models/best.pt')
    mapping=json.loads((root/'configs/classes.json').read_text())['class_to_idx']
    if mapping != predictor.mapping: raise ValueError('Checkpoint and dataset class mappings differ')
    manifest=pd.read_csv(root/'data/manifests/final_manifest.csv',keep_default_na=False)
    rows=[]
    for item in manifest[manifest.split=='test'].itertuples():
        with Image.open(root/'data/processed'/item.relative_path) as im:
            result=predictor.predict(np.asarray(im.convert('RGB')))
        rows.append(dict(id=item.id,true=int(item.class_index),predicted=result['class_id'],
                         confidence=result['confidence'],inference_ms=result['inference_ms']))
    if not rows: raise ValueError('Empty test split')
    data=pd.DataFrame(rows);labels=list(range(len(mapping)))
    report=classification_report(data.true,data.predicted,labels=labels,target_names=predictor.classes,output_dict=True,zero_division=0)
    metrics=dict(accuracy=accuracy_score(data.true,data.predicted),macro_f1=f1_score(data.true,data.predicted,labels=labels,average='macro',zero_division=0),weighted_f1=f1_score(data.true,data.predicted,average='weighted',zero_division=0),latency_ms_mean=data.inference_ms.mean(),report=report)
    out=root/'results/classifier';out.mkdir(exist_ok=True,parents=True)
    if (out/'test_metrics.json').exists(): raise FileExistsError('Test results already exist; preserve the recorded evaluation.')
    data.to_csv(out/'test_predictions.csv',index=False)
    pd.DataFrame(confusion_matrix(data.true,data.predicted,labels=labels),index=predictor.classes,columns=predictor.classes).to_csv(out/'confusion_matrix.csv')
    (out/'test_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in metrics.items() if k!='report'},indent=2))


if __name__=='__main__': main()
