import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from wildtrack.processing.filters import FilterConfig, apply_filters, has_geometric_changes
from wildtrack.processing.video import aggregate_timeline, process_video
from wildtrack.processing.lab01_color import brightness, constract, logarithm_trans, histogram_equa


class ProcessingTests(unittest.TestCase):
    # Kiểm tra filter mặc định giữ nguyên ảnh RGB.
    def test_identity_preserves_rgb_and_original(self):
        a=np.zeros((30,40,3),dtype=np.uint8);a[:,:,0]=200
        b=apply_filters(a)
        np.testing.assert_array_equal(a,b)
        b[0,0]=0
        self.assertEqual(a[0,0,0],200)

    # Kiểm tra giảm sáng không bị tràn số không dấu.
    def test_negative_brightness_clips_without_unsigned_wrap(self):
        a=np.full((5,7,3),10,dtype=np.uint8)
        self.assertFalse(apply_filters(a,FilterConfig(brightness=-50)).any())

    # Kiểm tra histogram dùng đúng CDF ảnh xám của Lab01.
    def test_lab01_histogram_uses_grayscale_cdf_without_cdf_min_subtraction(self):
        # Lab01 maps a constant image to 255. OpenCV equalizeHist keeps it unchanged.
        a=np.full((3,4,3),30,dtype=np.uint8)
        self.assertTrue((histogram_equa(a)==255).all())
        result=apply_filters(a,FilterConfig(equalize=True))
        self.assertEqual(result.shape,a.shape)
        self.assertTrue((result==255).all())
        gray=np.array([[0,0],[128,255]],dtype=np.uint8)
        np.testing.assert_array_equal(histogram_equa(gray),[[128,128],[191,255]])

    # Kiểm tra từng phép biến đổi màu đều chặn giá trị hợp lệ.
    def test_color_chain_clips_each_lab01_operation(self):
        a=np.array([[[0,100,255],[128,200,30]]],dtype=np.uint8)
        expected=logarithm_trans(brightness(constract(a,1.5),20))
        np.testing.assert_array_equal(apply_filters(a,FilterConfig(contrast=1.5,brightness=20,logarithm=True)),expected)

    # Kiểm tra ảnh trống và cấu hình sai đều báo lỗi.
    def test_empty_image_and_invalid_config_raise_value_error(self):
        with self.assertRaises(ValueError):apply_filters(np.zeros((0,0),dtype=np.uint8))
        for config in ({'brightness':'20'},{'saturation':None},{'rotation':float('nan')},
                       {'equalize':'false'},{'median':True},{'contrast':-1}):
            with self.subTest(config=config),self.assertRaises(ValueError):FilterConfig(**config)

    # Kiểm tra kích thước hình học và kernel filter.
    def test_geometry_and_kernel_validation(self):
        a=np.full((30,40,3),200,dtype=np.uint8)
        self.assertEqual(apply_filters(a,FilterConfig(resize=0.5)).shape,(15,20,3))
        self.assertEqual(apply_filters(a,FilterConfig(resize=0.5),fixed_canvas=True).shape,a.shape)
        with self.assertRaises(ValueError): apply_filters(a,FilterConfig(median=2))

    # Kiểm tra filter màu không thay đổi tọa độ box.
    def test_color_filters_preserve_detection_coordinates(self):
        self.assertFalse(has_geometric_changes(FilterConfig(saturation=2,brightness=20)))
        self.assertTrue(has_geometric_changes(FilterConfig(flip=True)))
        self.assertTrue(has_geometric_changes(FilterConfig(rotation=5)))
        self.assertTrue(has_geometric_changes(FilterConfig(resize=0.5)))

    # Kiểm tra timeline lấy trung bình xác suất và tách nhánh.
    def test_timeline_averages_probabilities_and_separates_branches(self):
        data=[dict(timestamp=0,branch='original',probabilities=[.6,.4]),
              dict(timestamp=1,branch='original',probabilities=[.1,.9]),
              dict(timestamp=1,branch='processed',probabilities=[.9,.1]),
              dict(timestamp=6,branch='original',probabilities=[.8,.2])]
        result=aggregate_timeline(data,5)
        first=result[0]
        self.assertEqual(first['class_id'],1)
        self.assertEqual(first['frame_count'],2)
        self.assertAlmostEqual(first['confidence'],65)
        self.assertEqual(len(result),3)

    # Kiểm tra video giữ số frame, FPS và cặp nhánh đồng bộ.
    def test_video_keeps_frame_count_fps_and_matching_branches(self):
        class FakePredictor:
            classes=['fixture','other']
            # Dự đoán nhãn và xác suất cho một ảnh.
            def predict(self,image):
                return dict(class_id=0,class_name='fixture',confidence=80,probabilities=[.8,.2],inference_ms=0)
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source.mp4';target=Path(tmp)/'output.mp4'
            writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),10,(64,48))
            self.assertTrue(writer.isOpened())
            for i in range(20): writer.write(np.full((48,64,3),i*10,dtype=np.uint8))
            writer.release()
            events=list(process_video(source,target,FilterConfig(),FakePredictor(),stride=5))
            self.assertTrue(events[-1]['complete'])
            self.assertEqual(events[-1]['frames'],20)
            self.assertEqual([p['frame_count'] for p in events[-1]['timeline']],[4,4])
            self.assertEqual([p['class_name'] for p in events[-1]['timeline']],['fixture','fixture'])
            capture=cv2.VideoCapture(str(target))
            try:
                self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),20)
                self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),128)
                self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS),10)
            finally: capture.release()
            iterator=process_video(source,target,FilterConfig())
            next(iterator);iterator.close()
            self.assertFalse(target.exists())

    # Kiểm tra mỗi frame lấy mẫu có kết quả suy luận thật.
    def test_video_emits_real_prediction_for_each_frame(self):
        class FakePredictor:
            classes=['lion']
            # Khởi tạo dữ liệu và cấu hình cho đối tượng.
            def __init__(self): self.calls=0
            # Dự đoán nhãn và xác suất cho một ảnh.
            def predict(self,image):
                self.calls+=1
                return dict(class_id=0,class_name='lion',confidence=90.,probabilities=[1.],status='classified',inference_ms=1.)
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source.mp4';target=Path(tmp)/'output.mp4'
            writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),10,(64,48))
            for _ in range(3): writer.write(np.zeros((48,64,3),dtype=np.uint8))
            writer.release()
            predictor=FakePredictor(); records=[]
            events=list(process_video(source,target,FilterConfig(),predictor,stride=1,
                                      on_prediction=lambda index,t,branch,p:records.append((index,branch,p['class_name']))))
            samples=[event for event in events if 'predictions' in event]
            self.assertEqual([event['frame_index'] for event in samples],[0,1,2])
            self.assertEqual(len(records),6)
            self.assertEqual(predictor.calls,3)
            self.assertEqual(samples[1]['predictions']['original']['class_name'],'lion')
            self.assertTrue(samples[1]['predictions']['original']['image'].startswith('data:image/jpeg;base64,'))


if __name__=='__main__': unittest.main()
