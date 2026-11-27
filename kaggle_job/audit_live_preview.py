"""Exercise actual selected networks with a paced pan of an existing giraffe frame.

The camera transport is simulated. This checks inference/continuous-preview wiring,
not recognition accuracy on a new live animal video.
"""
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from wildtrack.classification.detection import AnimalDetector,ScenePredictor
from wildtrack.classification.model import Predictor
from wildtrack.processing.filters import FilterConfig
from wildtrack.processing.live import LiveSession,PreviewTracker

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/convnext_live_preview_20261126'


class PacedFrame:
    # Khởi tạo dữ liệu và cấu hình cho đối tượng.
    def __init__(self):
        self.frame=cv2.imread(str(ROOT/'results/giraffe_live_audit_20261126/frame_1_original_image.jpg'));self.index=0;self.closed=False
    # Kiểm tra nguồn video đã mở thành công hay chưa.
    def isOpened(self):return not self.closed
    # Tạo frame giả lập chuyển động từ ảnh đã lưu.
    def read(self):
        time.sleep(.07);self.index+=1
        shift=round(10*np.sin(self.index/45))
        return True,cv2.warpAffine(self.frame,np.array([[1.,0.,shift],[0.,1.,0.]]),(self.frame.shape[1],self.frame.shape[0]),borderMode=cv2.BORDER_REFLECT)
    # Giải phóng nguồn video đang giữ.
    def release(self):self.closed=True


# Kiểm tra tốc độ preview khi model đang suy luận.
def main():
    OUT.mkdir(exist_ok=True)
    classifier=Predictor(ROOT/'results/convnext_calibration_20261126/best.pt',device='cpu')
    scene=ScenePredictor(classifier,AnimalDetector(ROOT/'models/detection/MDV6-yolov10-e-1280.pt'))
    session=LiveSession('http://camera.local/preview-audit',FilterConfig(),scene,threading.Lock(),capture_factory=lambda _:PacedFrame())
    frame_times=[];rendered_with_boxes=[];inferences={};errors=[]
    # Đọc liên tục các frame preview để đo tốc độ.
    def consume():
        try:
            for jpeg in session.preview_frames():
                frame_times.append(time.monotonic())
                if len(frame_times)%20==0:(OUT/'preview_latest.jpg').write_bytes(jpeg.split(b'\r\n\r\n',1)[1][:-2])
        except Exception as exc:errors.append(str(exc))
    session.start();thread=threading.Thread(target=consume,daemon=True);thread.start();start=time.monotonic();tracker=PreviewTracker()
    try:
        while time.monotonic()-start<22:
            state=session.status()
            if state['state']=='error':raise RuntimeError(state['error'])
            if state['result']:
                result=state['result'];inferences[result['frame_seq']]=result['original']['class_name']
                with session.lock:frame=session.latest.copy();timestamp=session.latest_received_at
                tracker.update(frame,result,timestamp)
                if tracker.tracks:rendered_with_boxes.append(time.monotonic())
            time.sleep(.15)
    finally:
        session.stop();thread.join(timeout=3)
    elapsed=time.monotonic()-start
    report=dict(source='Simulated paced pan of saved giraffe frame; real ConvNeXt + MegaDetector inference; not new livestream accuracy evidence.',
                elapsed_seconds=elapsed,preview_frames=len(frame_times),preview_fps=len(frame_times)/elapsed,inferences=inferences,
                polls_with_overlay_tracks=len(rendered_with_boxes),errors=errors,
                checks=dict(continuous_preview=len(frame_times)>30 and len(frame_times)>3*len(inferences),
                            real_inference=len(inferences)>=2 and all(label=='giraffe' for label in inferences.values()),
                            overlay_survives_inference_delay=len(rendered_with_boxes)>3,no_errors=not errors))
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    if not all(report['checks'].values()):raise RuntimeError('Live preview audit did not pass')


if __name__=='__main__':main()
