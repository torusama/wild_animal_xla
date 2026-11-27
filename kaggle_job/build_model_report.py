"""Freeze current model's measured metrics before removing obsolete checkpoints."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report,confusion_matrix
import torch

ROOT=Path(__file__).resolve().parents[1]


# Tổng hợp số liệu thực thành báo cáo model.
def main():
    selection=json.loads((ROOT/'models/scene_selection.json').read_text())
    saved=torch.load(ROOT/selection['checkpoint'],map_location='cpu',weights_only=True)
    classes=sorted(saved['class_to_idx'],key=saved['class_to_idx'].get)
    cache=np.load(ROOT/'results/convnext_calibration_20261126/validation_logits.npz')
    logits=cache['logits'].copy();logits[:,18]-=saved['config']['coverage_calibration']['selected']['delta']
    z=logits-logits.max(1,keepdims=True);prob=np.exp(z);prob/=prob.sum(1,keepdims=True)
    mask=cache['kinds']==0;truth=cache['truth'][mask];pred=prob[mask].argmax(1);confidence=prob[mask].max(1)
    metrics=classification_report(truth,pred,labels=list(range(18)),target_names=classes[:18],output_dict=True,zero_division=0)
    evaluation=json.loads((ROOT/'results/convnext_calibrated_evaluation_20261126/metrics.json').read_text())
    assert abs(float((truth==pred).mean())-evaluation['models']['candidate']['known_accuracy'])<1e-10
    reliability=[];ece=0.
    for left in np.arange(0,1,.1):
        right=min(1.,left+.1);m=(confidence>=left)&(confidence<right if right<.999 else confidence<=1)
        if m.any():
            acc=float((truth[m]==pred[m]).mean());conf=float(confidence[m].mean());n=int(m.sum());ece+=n/len(truth)*abs(acc-conf)
            reliability.append(dict(lower=float(left),upper=float(right),n=n,accuracy=acc,confidence=conf))
    manifest=json.loads((ROOT/'data/openimages_context_20261126/manifest.json').read_text())
    excluded={(r['id'],r['class_slug']) for r in json.loads((ROOT/'data/detector_crop_review_20261126/review_decisions.json').read_text()) if r.get('exclude_source_from_train')}
    dataset=[dict(label=cls,train=sum(r['split']=='train' and r['class_slug']==cls and (r['id'],r['class_slug']) not in excluded for r in manifest),validation=sum(r['split']=='val' and r['class_slug']==cls for r in manifest)) for cls in classes[:18]]
    fresh=json.loads((ROOT/'results/convnext_calibrated_evaluation_20261126/fresh_known_candidate.json').read_text())
    errors=[dict(truth=r['class_slug'],prediction=r['predicted'],confidence=r['confidence'],source_id=r['id']) for r in fresh if r['predicted']!=r['class_slug']]
    history=json.loads((ROOT/'results/kaggle_convnext_download_20261126/convnext-open-pilot/history.json').read_text())
    report=dict(schema=1,name='WildTrack Vision',id='wildtrack',version=selection['version'],architecture='ConvNeXt Tiny',
                detector='MegaDetector v6 · YOLOv10 Extra',classes=classes,output_labels=19,target_classes=18,
                method='Backbone ImageNet cố định; học đầu phân lớp 19 đầu ra và hiệu chỉnh logit Unknown trên validation.',
                checkpoint_sha256=selection['checkpoint_sha256'],detector_sha256=selection['detector_sha256'],
                metrics=evaluation['models']['candidate'],baseline_metrics=evaluation['models']['baseline'],
                confusion=dict(labels=classes,matrix=confusion_matrix(truth,pred,labels=list(range(19))).tolist(),n=len(truth),split='Validation crop · đã dùng để chọn model'),
                per_class=[dict(label=c,**metrics[c]) for c in classes[:18]],dataset=dataset,
                history=[r for r in history if 'tight_macro_f1' in r],selected_step=saved['config']['selected']['epoch'],
                reliability=reliability,ece=ece,fresh_errors=errors,
                localization=json.loads((ROOT/'results/convnext_end_to_end_20261126/metrics.json').read_text()),
                runtime=json.loads((ROOT/'results/convnext_runtime_audit_20261126/summary.json').read_text()),
                limitations=['Validation đã tái sử dụng để chọn và hiệu chỉnh model; chưa phải test độc lập.',
                             'Bộ ảnh bổ sung 51 ảnh được AI review, có một nhãn nguồn được sửa sau đánh giá; không phải kiểm tra mù.',
                             'Recall khoanh vùng yếu với động vật dưới nước và rắn; box bị cắt có thể phân lớp sai.',
                             'Ma trận nhầm lẫn, precision, recall, F1 và ECE ở đây tính trên 329 crop validation; không đại diện mọi livestream.',
                             'Unknown là nhãn từ chối ngoài 18 lớp, không phải một loài động vật.'],
                sources=['results/convnext_calibrated_evaluation_20261126/metrics.json','results/convnext_calibration_20261126/validation_logits.npz','results/convnext_end_to_end_20261126/metrics.json'])
    (ROOT/'models/model_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Frozen current report: accuracy',report['metrics']['known_accuracy'],'ECE',ece,'confusion samples',len(truth),flush=True)


if __name__=='__main__':main()
