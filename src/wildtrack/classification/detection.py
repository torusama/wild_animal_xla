"""Local MegaDetector animal proposals followed by the 18-species classifier."""
import math
import time

import cv2
import numpy as np
from PIL import Image


class AnimalDetector:
    # Nạp MegaDetector và cấu hình ngưỡng phát hiện.
    def __init__(self, weights, device='cpu', threshold=.2):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        if self.model.names.get(0) != 'animal':
            raise ValueError('Expected MegaDetector animal/person/vehicle weights')
        self.device = device
        self.threshold = threshold

    # Tìm các vùng động vật bằng MegaDetector.
    def detect(self, image):
        # PIL is explicitly RGB; numpy inputs to Ultralytics are interpreted as BGR.
        result = self.model.predict(Image.fromarray(image), imgsz=1280,
                                    conf=self.threshold, classes=[0], max_det=20,
                                    device=self.device, verbose=False)[0]
        return [{'box': row[:4], 'detector_confidence': row[4]}
                for row in result.boxes.data.cpu().tolist()]


# Giới hạn vùng crop trong ảnh và thêm phần đệm.
def crop_bounds(box, width, height, padding=.1):
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        return None
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return None
    dx, dy = (x2-x1)*padding, (y2-y1)*padding
    bounds = (max(0, math.floor(x1-dx)), max(0, math.floor(y1-dy)),
              min(width, math.ceil(x2+dx)), min(height, math.ceil(y2+dy)))
    return bounds if bounds[2] > bounds[0] and bounds[3] > bounds[1] else None


class ScenePredictor:
    """Abstain on missing proposals; classify each proposal, never the whole scene."""
    # Ghép detector với classifier và ngưỡng chấp nhận loài.
    def __init__(self, classifier, detector, species_threshold=.6):
        self.classifier = classifier
        self.detector = detector
        self.classes = classifier.classes
        self.species_threshold = species_threshold

    # Dự đoán nhãn và xác suất cho một ảnh.
    def predict(self, image):
        start=time.perf_counter()
        proposals=self.detector.detect(image)
        detector_ms=(time.perf_counter()-start)*1000
        result=self.predict_with_proposals(image,proposals)
        result['classification_ms']=result['inference_ms']
        result['detector_ms']=detector_ms
        result['inference_ms']=(time.perf_counter()-start)*1000
        return result

    # Phân loại các vùng động vật đã được xác định.
    def predict_with_proposals(self, image, proposals):
        """Reclassify edited pixels using boxes from an aligned source image."""
        start = time.perf_counter()
        image = np.asarray(image, dtype=np.uint8)
        height, width = image.shape[:2]
        detections = []
        valid=[];crops=[]
        for proposal in proposals:
            bounds = crop_bounds(proposal['box'], width, height)
            if bounds is None:
                continue
            x1, y1, x2, y2 = bounds
            valid.append((proposal,bounds));crops.append(image[y1:y2, x1:x2])
        batch_predict=getattr(self.classifier,'predict_batch',None)
        predictions=batch_predict(crops) if callable(batch_predict) and crops else [self.classifier.predict(crop) for crop in crops]
        if len(predictions)!=len(valid):raise ValueError('Classifier returned an invalid batch length')
        for (proposal,bounds),prediction in zip(valid,predictions):
            status = 'classified' if not prediction.get('is_unknown',False) and prediction['confidence'] >= self.species_threshold*100 else 'uncertain'
            detections.append(dict(prediction, box=list(crop_bounds(proposal['box'], width, height, padding=0)),
                                   crop_box=list(bounds),
                                   detector_confidence=proposal['detector_confidence'],
                                   status=status))
        detections.sort(key=lambda d: d['detector_confidence'], reverse=True)
        result = dict(class_id=None, class_name='Chưa phát hiện động vật',
                      confidence=0., probabilities=[0.]*len(self.classes), status='no_detection')
        if detections:
            # Use a classified animal for the summary; fall back to the best proposal if all are uncertain.
            classified = [d for d in detections if d['status'] == 'classified']
            summary = max(classified, key=lambda d: (d['confidence'], d['detector_confidence'])) if classified else detections[0]
            result.update({k: summary[k] for k in ('class_id','class_name','confidence','probabilities','status')})
            if result['status'] == 'uncertain':
                result.update(class_id=None, class_name='Unknown')
        result.update(detections=detections, inference_ms=(time.perf_counter()-start)*1000,
                      species_threshold=self.species_threshold,
                      selection='highest_species_confidence',
                      note='Ngưỡng thử nghiệm; detector có thể bỏ sót, loài ngoài 18 lớp vẫn có thể bị nhận nhầm.')
        return result


# Vẽ bounding box và nhãn dự đoán lên ảnh.
def annotate_detections(image, prediction):
    output = np.asarray(image).copy()
    height, width = output.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, min(0.75, width / 1600))
    thickness = 2 if width >= 800 else 1
    for detection in prediction.get('detections', []):
        x1, y1, x2, y2 = [int(round(v)) for v in detection['box']]
        color = (40, 200, 80) if detection['status'] == 'classified' else (255, 180, 40)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        label = (f"{detection['class_name']} {detection['confidence']:.0f}%"
                 if detection['status'] == 'classified'
                 else 'Unknown')
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        label_x = max(0, min(x1, max(0, width - tw - 6)))
        if y1 >= th + 8:
            box_top = y1 - th - 8
            text_y = y1 - 4
        else:
            box_top = max(0, y1)
            text_y = min(height - baseline - 2, box_top + th + 4)
        box_bottom = min(height, box_top + th + baseline + 6)
        box_right = min(width, label_x + tw + 6)
        cv2.rectangle(output, (label_x, box_top), (box_right, box_bottom), color, cv2.FILLED)
        cv2.putText(output, label, (label_x + 3, text_y), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
    return output
