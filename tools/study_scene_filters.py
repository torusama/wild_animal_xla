"""Compare actual detector + classifier outputs on bundled, unlabeled demo scenes.

This measures behavior/latency, not accuracy: the demo files have no verified
whole-scene ground truth. Detection is rerun for every condition.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from wildtrack.classification.model import Predictor
from wildtrack.classification.detection import AnimalDetector, ScenePredictor
from wildtrack.classification.selection import scene_assets, verify_scene_assets
from wildtrack.processing.filters import FilterConfig, apply_filters

ROOT=Path(__file__).resolve().parents[1]


# So sánh filter bằng pipeline thật trên các ảnh demo.
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/filter_study/scene_demo')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    assets=scene_assets(ROOT);verify_scene_assets(assets)
    classifier=Predictor(assets['checkpoint'])
    predictor=ScenePredictor(classifier,AnimalDetector(assets['detector'],str(classifier.device)))
    conditions={'original':FilterConfig(),'darken':FilterConfig(brightness=-40),
                'lab01_histogram':FilterConfig(equalize=True),'rotate_15':FilterConfig(rotation=15)}
    rows=[]
    for name in ('lion','tiger','penguin'):
        path=ROOT/'web/samples'/(name+'.jpg')
        with Image.open(path) as image:original=np.asarray(image.convert('RGB'))
        for condition,config in conditions.items():
            start=time.perf_counter();filtered=apply_filters(original,config)
            filter_ms=(time.perf_counter()-start)*1000
            prediction=predictor.predict(filtered)
            rows.append(dict(file=path.relative_to(ROOT).as_posix(),image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             condition=condition,filter_ms=filter_ms,prediction=prediction))
            print(name,condition,prediction['class_name'],round(prediction['confidence'],2),flush=True)
    report=dict(model_version=assets['version'],checkpoint_sha256=assets['checkpoint_sha256'],
                detector_sha256=assets['detector_sha256'],scope='full detector + classifier pipeline',
                detector_policy='Rerun detector for each condition; image API reuses original boxes for aligned color filters.',
                limits='Unlabeled demo scenes. Confidence and label changes are not accuracy. First inference includes warmup.',rows=rows)
    (args.output/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
