import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from wildtrack.classification.detection import ScenePredictor, crop_bounds
from wildtrack.processing.filters import FilterConfig
from wildtrack.processing.video import process_video


class Classifier:
    classes=['lion','tiger']
    # Khởi tạo dữ liệu và cấu hình cho đối tượng.
    def __init__(self, confidence=90): self.seen=[];self.confidence=confidence
    # Dự đoán nhãn và xác suất cho một ảnh.
    def predict(self, image):
        self.seen.append(image.copy())
        return dict(class_id=0,class_name='lion',confidence=self.confidence,
                    probabilities=[self.confidence/100,1-self.confidence/100],inference_ms=1.)


class Detector:
    # Khởi tạo dữ liệu và cấu hình cho đối tượng.
    def __init__(self, boxes): self.boxes=boxes;self.calls=0
    # Tìm các vùng động vật bằng MegaDetector.
    def detect(self, image): self.calls+=1;return self.boxes


class SceneTests(unittest.TestCase):
    # Kiểm tra batch crop khớp box và chọn nhãn tự tin nhất.
    def test_batch_crops_preserve_box_alignment_and_highest_confidence_summary(self):
        class BatchClassifier(Classifier):
            # Chia danh sách ảnh thành các batch để dự đoán.
            def predict_batch(self,images):
                self.batch=[image.copy() for image in images]
                return [dict(class_id=i,class_name=self.classes[i],confidence=80.+10*i,probabilities=[.8,.2] if i==0 else [.1,.9],inference_ms=1.) for i in range(len(images))]
            # Dự đoán nhãn và xác suất cho một ảnh.
            def predict(self,image):raise AssertionError('Should batch the animal crops')
        classifier=BatchClassifier();image=np.zeros((100,100,3),dtype=np.uint8);image[:,50:]=200
        proposals=[dict(box=[10,10,30,30],detector_confidence=.9),dict(box=[60,10,80,30],detector_confidence=.8)]
        result=ScenePredictor(classifier,Detector(proposals)).predict(image)
        self.assertEqual(result['class_name'],'tiger')
        self.assertEqual(result['confidence'],90.)
        self.assertEqual(classifier.batch[0].mean(),0.)
        self.assertEqual(classifier.batch[1].mean(),200.)
        self.assertEqual(result['detections'][1]['box'],[60,10,80,30])

    # Kiểm tra không có box thì không phân loại nền thành loài.
    def test_no_proposals_abstains_without_classifying_background(self):
        classifier=Classifier()
        scene=ScenePredictor(classifier,Detector([]))
        p=scene.predict(np.zeros((100,200,3),dtype=np.uint8))
        self.assertEqual(p['status'],'no_detection')
        self.assertIsNone(p['class_id'])
        self.assertEqual(p['probabilities'],[0.,0.])
        self.assertEqual(classifier.seen,[])

    # Kiểm tra box được giới hạn và crop riêng theo RGB.
    def test_proposals_are_clipped_and_classified_as_separate_rgb_crops(self):
        image=np.zeros((100,200,3),dtype=np.uint8);image[:,:,0]=125
        classifier=Classifier()
        scene=ScenePredictor(classifier,Detector([
            dict(box=[-5,10,40,50],detector_confidence=.7),
            dict(box=[150,50,210,110],detector_confidence=.9)]))
        result=scene.predict(image)
        self.assertEqual(len(classifier.seen),2)
        self.assertLess(classifier.seen[0].shape[1],200)
        self.assertEqual(classifier.seen[0][0,0].tolist(),[125,0,0])
        self.assertEqual(result['detections'][0]['detector_confidence'],.9)
        self.assertEqual(result['status'],'classified')

    # Kiểm tra confidence thấp giữ trạng thái chưa chắc chắn.
    def test_low_species_score_remains_uncertain(self):
        result=ScenePredictor(Classifier(55),Detector([dict(box=[10,10,30,30],detector_confidence=.99)])).predict(np.zeros((40,40,3),dtype=np.uint8))
        self.assertEqual(result['status'],'uncertain')
        self.assertIsNone(result['class_id'])
        self.assertEqual(result['detections'][0]['class_name'],'lion')

    # Kiểm tra đầu ra Unknown không bị coi là loài mục tiêu.
    def test_learned_unknown_is_not_promoted_as_a_target_animal(self):
        class UnknownClassifier:
            classes=['lion','unknown']
            # Dự đoán nhãn và xác suất cho một ảnh.
            def predict(self,image):
                return dict(class_id=1,class_name='Unknown',is_unknown=True,confidence=98.,probabilities=[.02,.98],inference_ms=1.)
        result=ScenePredictor(UnknownClassifier(),Detector([dict(box=[0,0,20,20],detector_confidence=.99)])).predict(np.zeros((30,30,3),dtype=np.uint8))
        self.assertEqual(result['status'],'uncertain')
        self.assertIsNone(result['class_id'])
        self.assertEqual(result['class_name'],'Unknown')

    # Kiểm tra nhãn ảnh lấy vùng được chấp nhận tự tin nhất.
    def test_summary_uses_highest_species_confidence_among_classified_proposals(self):
        class PerCropClassifier:
            classes=['lion','tiger','giraffe']
            # Dự đoán nhãn và xác suất cho một ảnh.
            def predict(self, image):
                value=image[0,0,0]
                class_id,confidence=(0,55.) if value == 50 else (1,75.) if value == 70 else (2,90.)
                probabilities=[0.,0.,0.]
                probabilities[class_id]=confidence/100
                return dict(class_id=class_id,class_name=self.classes[class_id],confidence=confidence,
                            probabilities=probabilities,inference_ms=1.)

        image=np.zeros((100,100,3),dtype=np.uint8)
        image[:23,:23]=50
        image[:23,28:53]=70
        image[:23,58:83]=90
        scene=ScenePredictor(PerCropClassifier(),Detector([
            dict(box=[0,0,20,20],detector_confidence=.99),
            dict(box=[30,0,50,20],detector_confidence=.95),
            dict(box=[60,0,80,20],detector_confidence=.7)]))
        result=scene.predict(image)
        self.assertEqual(result['detections'][0]['status'],'uncertain')
        self.assertEqual(result['class_name'],'giraffe')
        self.assertEqual(result['confidence'],90.)
        self.assertEqual(result['selection'],'highest_species_confidence')

    # Kiểm tra phân loại lại pixel sau filter với box tham chiếu.
    def test_reclassifies_filtered_pixels_using_reference_boxes(self):
        class PixelClassifier:
            classes=['source','filtered']
            # Khởi tạo dữ liệu và cấu hình cho đối tượng.
            def __init__(self): self.seen=[]
            # Dự đoán nhãn và xác suất cho một ảnh.
            def predict(self, image):
                self.seen.append(image.copy())
                class_id=int(image[0,0,0] > 100)
                return dict(class_id=class_id,class_name=self.classes[class_id],confidence=90.,
                            probabilities=[1.-class_id,class_id],inference_ms=1.)

        detector=Detector([dict(box=[10,10,30,30],detector_confidence=.9)])
        classifier=PixelClassifier()
        scene=ScenePredictor(classifier,detector)
        source=np.full((50,50,3),20,dtype=np.uint8)
        edited=np.full((50,50,3),200,dtype=np.uint8)
        original=scene.predict(source)
        processed=scene.predict_with_proposals(edited,original['detections'])
        self.assertEqual(detector.calls,1)
        self.assertEqual(classifier.seen[-1][0,0,0],200)
        self.assertEqual(processed['class_name'],'filtered')
        self.assertEqual(processed['detections'][0]['box'],original['detections'][0]['box'])

    # Kiểm tra bỏ qua vùng crop rỗng hoặc không hợp lệ.
    def test_invalid_or_empty_bounds_are_ignored(self):
        for box in ([0,0,0,10],[float('nan'),0,10,10],[200,200,300,300]):
            self.assertIsNone(crop_bounds(box,100,100))

    # Kiểm tra mẫu video từ chối không biến thành lớp đầu tiên.
    def test_video_does_not_turn_abstention_into_first_species(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'input.mp4'; target=Path(d)/'out.mp4'
            writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),10,(64,48))
            self.assertTrue(writer.isOpened())
            for _ in range(10):writer.write(np.zeros((48,64,3),dtype=np.uint8))
            writer.release()
            scene=ScenePredictor(Classifier(),Detector([]))
            result=list(process_video(source,target,FilterConfig(),scene,stride=3))[-1]
            for window in result['timeline']:
                self.assertIsNone(window['class_id'])
                self.assertEqual(window['classified_frames'],0)
                self.assertEqual(window['abstained_frames'],4)
                self.assertEqual(window['confidence'],0.)


if __name__=='__main__':unittest.main()
