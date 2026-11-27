"""Stream constant-FPS files; compare matching frames on one synchronized canvas."""
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
import base64
import math
import cv2
import numpy as np
from .filters import FilterConfig, apply_filters, has_geometric_changes
from wildtrack.classification.detection import annotate_detections


# Gộp xác suất dự đoán theo cửa sổ thời gian.
def aggregate_timeline(predictions, window_seconds=5):
    if not math.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError('Window must be positive')
    buckets = defaultdict(list)
    for p in predictions:
        buckets[(int(p['timestamp']/window_seconds),p['branch'])].append(p)
    result = []
    for (window,branch), values in sorted(buckets.items()):
        classified = [p['probabilities'] for p in values if p.get('status','classified')=='classified']
        mean = np.mean(classified,axis=0) if classified else np.zeros_like(values[0]['probabilities'],dtype=float)
        result.append(dict(start_seconds=window*window_seconds,end_seconds=(window+1)*window_seconds,
                           branch=branch,frame_count=len(values),class_id=int(mean.argmax()) if classified else None,
                           classified_frames=len(classified),abstained_frames=len(values)-len(classified),
                           confidence=float(mean.max()*100) if classified else 0.,probabilities=mean.tolist()))
    return result


# Xử lý từng frame và xuất video so sánh hai nhánh.
def process_video(source, destination, config, predictor=None, stride=15, window_seconds=5, *, on_prediction=None, inference_lock=None):
    """Yield progress; closing the iterator cancels and releases the codecs.

    Export is RGB comparison converted to BGR for encoding. Audio is omitted.
    One frame is written per decoded frame. Inputs are treated as constant FPS.
    """
    if stride < 1:
        raise ValueError('Stride must be positive')
    if not math.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError('Window must be positive')
    cap = cv2.VideoCapture(str(source))
    writer = None
    # Accumulate probabilities per window instead of retaining every prediction.
    windows = {}
    last = {}
    index = 0
    completed = False
    try:
        if not cap.isOpened():
            raise ValueError('Cannot decode video')
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps <= 0 or min(width,height)<2:
            raise ValueError('Invalid video FPS or dimensions')
        # Even dimensions are required by common MP4 encoders.
        width -= width % 2; height -= height % 2
        writer = cv2.VideoWriter(str(destination),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width*2,height))
        if not writer.isOpened():
            raise RuntimeError('MP4 encoder unavailable')
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            original = cv2.cvtColor(frame[:height,:width],cv2.COLOR_BGR2RGB)
            processed = apply_filters(original,config,fixed_canvas=True)
            sampled = predictor is not None and index % stride == 0
            if sampled:
                with inference_lock if inference_lock is not None else nullcontext():
                    first = predictor.predict(original)
                    if config == FilterConfig():
                        second = first
                    elif callable(getattr(predictor, 'predict_with_proposals', None)) and not has_geometric_changes(config):
                        second = predictor.predict_with_proposals(processed, first.get('detections', []))
                    else:
                        second = predictor.predict(processed)
                for branch, p in [('original',first),('processed',second)]:
                    if on_prediction:on_prediction(index,index/fps,branch,p)
                    last[branch] = p
                    key=(int((index/fps)/window_seconds),branch)
                    probabilities=np.asarray(p['probabilities'],dtype=np.float64)
                    if key not in windows:
                        windows[key]=[np.zeros_like(probabilities),0,0]
                    if p.get('status','classified') == 'classified':
                        windows[key][0] += probabilities
                        windows[key][1] += 1
                    else:
                        windows[key][2] += 1
            panels = []
            for branch, image in [('original',original),('processed',processed)]:
                shown = annotate_detections(image, last.get(branch,{})) if index % stride == 0 else image
                panel = cv2.cvtColor(shown,cv2.COLOR_RGB2BGR)
                text = f'{branch} {index/fps:.2f}s'
                if branch in last:
                    p=last[branch]
                    prefix='prediction' if index % stride == 0 else 'last prediction'
                    text += f" | {prefix}: {p['class_name']} {p['confidence']:.1f}%"
                cv2.putText(panel,text,(8,24),cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,255),1,cv2.LINE_AA)
                panels.append(panel)
            writer.write(np.concatenate(panels,axis=1))
            index += 1
            if sampled:
                previews = {}
                for (branch, _), panel in zip([('original',original),('processed',processed)], panels):
                    scale = min(1., 640 / panel.shape[1])
                    thumb = cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else panel
                    ok, encoded = cv2.imencode('.jpg', thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if not ok:
                        raise RuntimeError('Cannot encode video frame preview')
                    p = last[branch]
                    previews[branch] = dict(image='data:image/jpeg;base64,'+base64.b64encode(encoded).decode('ascii'),
                                            class_name=p['class_name'], confidence=p['confidence'],
                                            status=p.get('status','classified'))
                yield dict(frames=index,total=total,complete=False,frame_index=index-1,
                           timestamp=(index-1)/fps, predictions=previews)
            elif index % 10 == 0:
                yield dict(frames=index,total=total,complete=False)
        if index == 0:
            raise ValueError('Video contains no decodable frames')
        if total > 0 and index < total-1:
            raise ValueError(f'Decode stopped early: {index}/{total} frames')
        writer.release(); writer=None
        completed=True
        timeline=[]
        for (window,branch),(probability_sum,count,abstained) in sorted(windows.items()):
            mean=probability_sum/count if count else probability_sum
            class_id=int(mean.argmax()) if count else None
            classes=getattr(predictor,'classes',None)
            timeline.append(dict(start_seconds=window*window_seconds,end_seconds=(window+1)*window_seconds,
                                 branch=branch,frame_count=count+abstained,classified_frames=count,
                                 abstained_frames=abstained,class_id=class_id,
                                 class_name=classes[class_id] if classes is not None and count else 'Unknown',
                                 confidence=float(mean.max()*100) if count else 0.,probabilities=mean.tolist()))
        yield dict(frames=index,total=total,complete=True,fps=fps,duration=index/fps,
                   audio='omitted',timeline=timeline)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not completed:
            Path(destination).unlink(missing_ok=True)
