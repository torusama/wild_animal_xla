"""Compare detector versions on targeted external scenes using one fixed classifier."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from wildtrack.classification.model import Predictor
from wildtrack.classification.detection import AnimalDetector, ScenePredictor, annotate_detections

ROOT=Path(__file__).resolve().parents[1]


# Đánh giá model ứng viên trên các cảnh ngoài dữ liệu.
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    torch.set_num_threads(4);args.output.mkdir(parents=True,exist_ok=True)
    classifier=Predictor(args.checkpoint,device='cpu')
    cases=[('multi_animal',Path('D:/SL-dong-vat-set-2130-1696935074.jpg'))]+[(f'giraffe_{i}',ROOT/f'results/giraffe_live_audit_20261126/frame_{i}_original_image.jpg') for i in range(1,5)]+[('empty_zoo',ROOT/'results/scene_pipeline_20261126/latest_original_image.jpg')]
    cases.extend((f'fresh_night_{i}',ROOT/f'results/fresh_stream_capture_20261126/frame_{i}.jpg') for i in range(1,4))
    rows=[]
    for variant in ('c','e-1280'):
        detector=AnimalDetector(ROOT/f'models/detection/MDV6-yolov10-{variant}.pt')
        for case,path in cases:
            im=np.array(Image.open(path).convert('RGB'));start=time.perf_counter();result=ScenePredictor(classifier,detector).predict(im)
            rows.append(dict(case=case,detector=variant,total_ms=(time.perf_counter()-start)*1000,result=result))
            Image.fromarray(annotate_detections(im,result)).save(args.output/f'{case}_{variant}.jpg')
            print(variant,case,result['class_name'],round(result['confidence'],2),'boxes',len(result['detections']),flush=True)
            (args.output/'external.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')


if __name__=='__main__':main()
