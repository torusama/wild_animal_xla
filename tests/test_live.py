import base64
from concurrent.futures import Future
import threading
import time
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import cv2
from fastapi.testclient import TestClient

import wildtrack.api as api
from wildtrack.classification.detection import annotate_detections
from wildtrack.processing.filters import FilterConfig
from wildtrack.processing.live import LiveSession, PreviewTracker, StreamResolutionError, is_youtube_url, resolve_stream_url, validate_stream_url


class FakeCapture:
    # Khởi tạo dữ liệu và cấu hình cho đối tượng.
    def __init__(self): self.closed = False
    # Kiểm tra nguồn video đã mở thành công hay chưa.
    def isOpened(self): return True
    # Đọc một frame từ nguồn video giả lập.
    def read(self):
        time.sleep(.02)
        return True, np.full((12, 16, 3), 10, dtype=np.uint8)
    # Giải phóng nguồn video đang giữ.
    def release(self): self.closed = True


class FakePredictor:
    classes = ['fixture']
    # Dự đoán nhãn và xác suất cho một ảnh.
    def predict(self, image):
        return {'class_id':0, 'class_name':'fixture', 'confidence':float(image[0,0,0]),
                'probabilities':[1.0], 'inference_ms':0}


class LiveTests(unittest.TestCase):
    # Chuẩn bị dữ liệu và môi trường tạm cho kiểm thử.
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root_patch=patch.object(api,'ROOT',Path(self.temp.name));self.root_patch.start();self.addCleanup(self.root_patch.stop)

    # Kiểm tra preview vẫn chạy khi chưa có kết quả suy luận.
    def test_preview_continues_without_inference_results(self):
        session=LiveSession('http://camera.local/feed',FilterConfig(),FakePredictor(),threading.Lock())
        with session.lock:
            session.state='live'
            session.latest=np.zeros((40,60,3),dtype=np.uint8)
            session.latest_seq=1
            session.latest_received_at=time.time()
        preview=session.preview_frames()
        first=next(preview)
        with session.lock:
            session.latest=np.full((40,60,3),255,dtype=np.uint8)
            session.latest_seq=2
        second=next(preview)
        a=cv2.imdecode(np.frombuffer(first.split(b'\r\n\r\n',1)[1][:-2],np.uint8),cv2.IMREAD_COLOR)
        b=cv2.imdecode(np.frombuffer(second.split(b'\r\n\r\n',1)[1][:-2],np.uint8),cv2.IMREAD_COLOR)
        self.assertLess(a.mean(),10);self.assertGreater(b.mean(),245)
        preview.close();session.stop()

    # Kiểm tra box di chuyển và bỏ vùng theo dõi đã mất.
    def test_tracker_moves_box_and_discards_expired_or_lost_detection(self):
        rng=np.random.default_rng(4)
        original=np.zeros((120,160,3),dtype=np.uint8)
        original[30:90,30:90]=rng.integers(0,255,(60,60,3),dtype=np.uint8)
        shifted=np.zeros_like(original);shifted[35:95,38:98]=original[30:90,30:90]
        encoded=cv2.imencode('.jpg',cv2.cvtColor(original,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,95])[1].tobytes()
        result={'frame_seq':1,'captured_at':100.,'original_image':'data:image/jpeg;base64,'+base64.b64encode(encoded).decode(),
                'original':{'detections':[{'box':[30,30,90,90],'status':'classified','class_name':'lion','confidence':90.}]}}
        tracker=PreviewTracker();tracker.update(shifted,result,100.5)
        self.assertEqual(len(tracker.tracks),1)
        x1,y1,_,_=tracker.tracks[0]['box']
        self.assertAlmostEqual(x1,38,delta=2);self.assertAlmostEqual(y1,35,delta=2)
        tracker.update(shifted,result,104.0);self.assertEqual(tracker.tracks,[])
        tracker.update(np.zeros_like(original),result,100.6);self.assertEqual(tracker.tracks,[])

    # Kiểm tra thời gian giữ box được giới hạn khi suy luận chậm.
    def test_slow_inference_gets_bounded_tracking_time_after_completion(self):
        original=np.random.default_rng(17).integers(0,255,(80,120,3),dtype=np.uint8)
        encoded=cv2.imencode('.jpg',cv2.cvtColor(original,cv2.COLOR_RGB2BGR))[1].tobytes()
        result=dict(frame_seq=1,captured_at=100.,processing_ms=4200.,
                    original_image='data:image/jpeg;base64,'+base64.b64encode(encoded).decode(),
                    original=dict(detections=[dict(box=[10,10,80,60],status='classified',class_name='lion',confidence=90.)]))
        tracker=PreviewTracker();shown=tracker.update(original,result,104.3)
        self.assertEqual(len(tracker.tracks),1)
        self.assertFalse(np.array_equal(original,shown))
        tracker.update(original,result,107.3);self.assertEqual(tracker.tracks,[])
        result['processing_ms']=100000.
        tracker.update(original,result,110.1);self.assertEqual(tracker.tracks,[])

    # Dọn môi trường tạm sau khi kiểm thử.
    def tearDown(self):
        with api.live_sessions_lock:
            for session in api.live_sessions.values(): session.stop()
            api.live_sessions.clear()

    # Kiểm tra chỉ chấp nhận giao thức stream cho phép.
    def test_url_only_accepts_http_https_rtsp(self):
        for url in ('http://localhost:8000/video', 'https://example.com/live.m3u8', 'rtsp://camera.local/live'):
            self.assertEqual(validate_stream_url(url),url)
        for url in ('file:///tmp/video', '0', 'http://', 'http://host:999999/path', 'http://host/\nheader'):
            with self.assertRaises(ValueError): validate_stream_url(url)

    # Kiểm tra YouTube được phân giải HLS và giữ nguồn khác.
    def test_youtube_live_resolves_hls_and_other_streams_are_unchanged(self):
        self.assertFalse(is_youtube_url('https://youtube.com.attacker.example/watch?v=x'))
        self.assertEqual(resolve_stream_url('rtsp://camera.local/feed'),'rtsp://camera.local/feed')
        info={'live_status':'is_live','formats':[
            {'protocol':'m3u8_native','vcodec':'avc1','height':360,'url':'https://example.com/360.m3u8'},
            {'protocol':'m3u8_native','vcodec':'avc1','height':480,'url':'https://example.com/480.m3u8'},
            {'protocol':'m3u8_native','vcodec':'avc1','height':720,'url':'https://example.com/720.m3u8'},
            {'protocol':'m3u8_native','vcodec':'none','height':480,'url':'https://example.com/audio.m3u8'},
        ]}
        with patch('yt_dlp.YoutubeDL') as youtube:
            youtube.return_value.__enter__.return_value.extract_info.return_value=info
            self.assertEqual(resolve_stream_url('https://www.youtube.com/watch?v=test'),'https://example.com/720.m3u8')
            youtube.return_value.__enter__.return_value.extract_info.assert_called_once_with('https://www.youtube.com/watch?v=test',download=False)
            info['live_status']='was_live'
            self.assertEqual(resolve_stream_url('https://youtu.be/test',with_metadata=True),('https://example.com/720.m3u8','recorded'))
            info['live_status']='is_upcoming'
            with self.assertRaises(StreamResolutionError): resolve_stream_url('https://youtu.be/test')

    # Kiểm tra frame video ghi sẵn đi theo vị trí yêu cầu.
    def test_recorded_frames_follow_requested_video_position(self):
        class SeekableCapture(FakeCapture):
            # Khởi tạo dữ liệu và cấu hình cho đối tượng.
            def __init__(self): super().__init__();self.position=0
            # Ghi tham số của nguồn video giả lập.
            def set(self, prop, value):
                if prop!=cv2.CAP_PROP_POS_MSEC:return False
                self.position=value;return True
            # Lấy tham số của nguồn video giả lập.
            def get(self, prop): return self.position if prop==cv2.CAP_PROP_POS_MSEC else 0
        session=LiveSession('https://youtu.be/fixture',FilterConfig(),FakePredictor(),threading.Lock(),capture_factory=lambda _:SeekableCapture())
        with patch('wildtrack.processing.live.resolve_stream_url',return_value=('http://video/stream','recorded')):
            session.start()
            for _ in range(100):
                if session.status()['source_type']=='recorded':break
                time.sleep(.02)
            session.update_video_time(12.5)
            for _ in range(100):
                state=session.status()
                if state['result']:break
                time.sleep(.03)
            self.assertEqual(state['state'],'recorded')
            self.assertEqual(state['result']['video_time'],12.5)
            session.update_video_time(45.0)
            for _ in range(100):
                state=session.status()
                if state['result'] and state['result']['video_time']==45.0:break
                time.sleep(.03)
            self.assertEqual(state['result']['video_time'],45.0)
            session.update_config(FilterConfig(brightness=20))
            for _ in range(100):
                state=session.status()
                if state['result'] and state['result']['processed']['confidence']==30:break
                time.sleep(.03)
            self.assertEqual(state['result']['video_time'],45.0)
            self.assertEqual(state['result']['processed']['confidence'],30)
            session.stop()

    # Kiểm tra nguồn lỗi không giữ kết quả cũ trên giao diện.
    def test_unreachable_stream_ends_with_error_and_no_stale_result(self):
        class ClosedCapture(FakeCapture):
            # Kiểm tra nguồn video đã mở thành công hay chưa.
            def isOpened(self): return False
        session=LiveSession('http://camera.local/feed',FilterConfig(),FakePredictor(),threading.Lock(),capture_factory=lambda _:ClosedCapture())
        session.start()
        session.reader.join(timeout=5)
        self.assertFalse(session.reader.is_alive())
        self.assertEqual(session.status()['state'],'error')
        self.assertIsNone(session.status()['result'])
        session.stop()

    # Kiểm tra video YouTube ghi sẵn được báo đúng trạng thái.
    def test_recorded_youtube_is_reported_as_recorded(self):
        session=LiveSession('https://www.youtube.com/watch?v=fixture',FilterConfig(),FakePredictor(),threading.Lock(),capture_factory=lambda _:FakeCapture())
        with patch('wildtrack.processing.live.resolve_stream_url',side_effect=StreamResolutionError('recorded video','recorded')):
            session.start()
            session.reader.join(timeout=5)
        state=session.status()
        self.assertEqual(state['state'],'error')
        self.assertEqual(state['source_type'],'recorded')
        self.assertIsNone(state['result'])
        session.stop()

    # Kiểm tra API đọc stream, đổi filter và dừng phiên.
    def test_api_reads_live_frames_applies_updated_filter_and_stops(self):
        captures=[]
        class FixtureSession(LiveSession):
            # Khởi tạo dữ liệu và cấu hình cho đối tượng.
            def __init__(self, url, config, predictor, lock):
                # Mở nguồn video giả lập cho kiểm thử.
                def open_capture(_):
                    capture=FakeCapture();captures.append(capture);return capture
                super().__init__(url, config, predictor, lock, capture_factory=open_capture)
        client=TestClient(api.app)
        with patch.object(api,'get_predictor',return_value=FakePredictor()), patch.object(api,'LiveSession',FixtureSession):
            response=client.post('/api/live',json={'url':'rtsp://camera.local/stream','model':'wildtrack'})
            self.assertEqual(response.status_code,200)
            ident=response.json()['id']
            for _ in range(100):
                state=client.get('/api/live/'+ident).json()
                if state['result']: break
                time.sleep(.03)
            self.assertEqual(state['state'],'live')
            self.assertEqual(client.get('/api/live/'+ident+'?position=604801').status_code,200)
            self.assertEqual(state['result']['original']['class_name'],'fixture')
            self.assertGreater(state['result']['frame_seq'],0)
            self.assertGreater(state['result']['captured_at'],0)
            self.assertEqual(state['result']['processed']['confidence'],10)
            session=api.find_live(ident)
            preview=session.preview_frames()
            part=next(preview)
            preview.close()
            self.assertTrue(part.startswith(b'--frame\r\nContent-Type: image/jpeg'))
            self.assertIn(b'\xff\xd8',part)
            self.assertEqual(client.post('/api/live',json={'url':'http://camera/stream'}).status_code,409)
            self.assertEqual(client.post('/api/live/'+ident+'/config',json={'config':'{"brightness":20}'}).status_code,200)
            for _ in range(100):
                state=client.get('/api/live/'+ident).json()
                if state['result'] and state['result']['processed']['confidence']==30: break
                time.sleep(.03)
            self.assertEqual(state['result']['original']['confidence'],10)
            self.assertEqual(state['result']['processed']['confidence'],30)
            self.assertEqual(client.post('/api/live/'+ident+'/stop').json()['state'],'stopped')
            self.assertEqual(client.get('/api/live/'+ident).json()['state'],'stopped')
            self.assertEqual(client.get('/api/live/'+ident+'/preview').status_code,409)
            for _ in range(100):
                if captures and captures[0].closed:break
                time.sleep(.02)
            self.assertTrue(captures[0].closed)

    # Kiểm tra frame đổi màu được phân loại lại trên box gốc.
    def test_color_filter_reclassifies_live_frame_using_original_boxes(self):
        class ReferencePredictor:
            classes=['source','edited']
            # Khởi tạo dữ liệu và cấu hình cho đối tượng.
            def __init__(self): self.reclassified=[]
            # Tạo kết quả dự đoán giả lập có bounding box.
            def _prediction(self,class_id,class_name,detections):
                return dict(class_id=class_id,class_name=class_name,confidence=90.,
                            probabilities=[1.-class_id,class_id],inference_ms=1.,detections=detections)
            # Dự đoán nhãn và xác suất cho một ảnh.
            def predict(self,image):
                detection=dict(box=[2,2,10,10],detector_confidence=.9,status='classified',
                               class_id=0,class_name='source',confidence=90.)
                return self._prediction(0,'source',[detection])
            # Phân loại các vùng động vật đã được xác định.
            def predict_with_proposals(self,image,proposals):
                self.reclassified.append((image.copy(),proposals))
                detection=dict(proposals[0],status='classified',class_id=1,
                               class_name='edited',confidence=90.)
                return self._prediction(1,'edited',[detection])

        base=ReferencePredictor()
        future=Future();future.set_result(base)
        predictor=api._AsyncPredictor(future)
        session=LiveSession('http://camera.local/feed',FilterConfig(brightness=20),
                            predictor,threading.Lock(),capture_factory=lambda _:FakeCapture())
        session.start()
        try:
            state=None
            for _ in range(100):
                state=session.status()
                if state['result'] and state['result']['processed']['class_name']=='edited':
                    break
                time.sleep(.02)
            self.assertIsNotNone(state['result'])
            self.assertEqual(state['result']['original']['class_name'],'source')
            self.assertEqual(state['result']['processed']['class_name'],'edited')
            self.assertTrue(base.reclassified)
            edited,proposals=base.reclassified[0]
            self.assertEqual(edited[0,0,0],30)
            self.assertEqual(proposals[0]['box'],[2,2,10,10])
        finally:
            session.stop()

    # Kiểm tra preview cập nhật dù mã frame không đổi.
    def test_preview_emits_updated_result_even_when_frame_seq_unchanged(self):
        frame = np.full((64, 96, 3), 80, dtype=np.uint8)
        encoded = cv2.imencode('.jpg', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        session = LiveSession('http://camera.local/feed', FilterConfig(), FakePredictor(), threading.Lock())
        with session.lock:
            session.state = 'live'
            session.latest = frame
            session.latest_seq = 1
            session.latest_received_at = 100.0
        preview = session.preview_frames()
        first = next(preview)
        img1 = cv2.imdecode(np.frombuffer(first.split(b'\r\n\r\n', 1)[1][:-2], np.uint8), cv2.IMREAD_COLOR)
        with session.lock:
            session.result = {
                'frame_seq': 1,
                'captured_at': 100.0,
                'original_image': 'data:image/jpeg;base64,' + base64.b64encode(encoded).decode(),
                'original': {'detections': [{'box': [10, 10, 50, 50], 'status': 'classified', 'class_name': 'giraffe', 'confidence': 94.0}]},
            }
        second = next(preview)
        img2 = cv2.imdecode(np.frombuffer(second.split(b'\r\n\r\n', 1)[1][:-2], np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(img1.shape, (64, 96, 3))
        self.assertEqual(img2.shape, (64, 96, 3))
        self.assertGreater(np.abs(img2.astype(int) - img1.astype(int)).mean(), 0.5)
        preview.close()
        session.stop()

    # Kiểm tra vẽ box sát biên không đổi kích thước ảnh.
    def test_annotate_detections_preserves_dimensions_for_edge_boxes(self):
        image = np.zeros((100, 160, 3), dtype=np.uint8)
        prediction = {'detections': [
            {'box': [140, 2, 159, 40], 'status': 'classified', 'class_name': 'giraffe', 'confidence': 92.0},
            {'box': [5, 5, 45, 55], 'status': 'uncertain', 'class_name': 'deer', 'confidence': 41.0},
        ]}
        annotated = annotate_detections(image, prediction)
        self.assertEqual(annotated.shape, image.shape)
        self.assertGreater(annotated.sum(), 0)

    # Kiểm tra bước tiến nhỏ dùng cách đọc frame tuần tự.
    def test_recorded_small_forward_step_uses_sequential_grab(self):
        class GrabCapture(FakeCapture):
            # Khởi tạo dữ liệu và cấu hình cho đối tượng.
            def __init__(self):
                super().__init__()
                self.position = 0.0
                self.seeks = 0
                self.grabs = 0
            # Ghi tham số của nguồn video giả lập.
            def set(self, prop, value):
                if prop != cv2.CAP_PROP_POS_MSEC: return False
                self.seeks += 1
                self.position = value
                return True
            # Tiến một frame trong nguồn video giả lập.
            def grab(self):
                self.grabs += 1
                self.position += 500.0
                return True
            # Lấy tham số của nguồn video giả lập.
            def get(self, prop):
                return self.position if prop == cv2.CAP_PROP_POS_MSEC else 0.0

        capture = GrabCapture()
        session = LiveSession('https://youtu.be/fixture', FilterConfig(), FakePredictor(), threading.Lock(), capture_factory=lambda _: capture)
        with patch('wildtrack.processing.live.resolve_stream_url', return_value=('http://video/stream', 'recorded')):
            session.start()
            for _ in range(100):
                if session.status()['source_type'] == 'recorded': break
                time.sleep(.02)
            session.update_video_time(1.0)
            for _ in range(100):
                state = session.status()
                if state['result'] and state['result']['video_time'] == 1.0: break
                time.sleep(.02)
            self.assertEqual(capture.seeks, 1)
            session.update_video_time(2.5)
            for _ in range(100):
                state = session.status()
                if state['result'] and state['result']['video_time'] >= 2.0: break
                time.sleep(.02)
            self.assertEqual(capture.seeks, 1)
            self.assertGreater(capture.grabs, 0)
            session.stop()

    # Kiểm tra nạp model nền không gây khóa luồng.
    def test_async_predictor_reports_ready_state_and_resolves_without_deadlock(self):
        fut = Future()
        async_pred = api._AsyncPredictor(fut)
        session = LiveSession('http://camera.local/feed', FilterConfig(), async_pred, threading.Lock(), capture_factory=lambda _: FakeCapture())
        session.start()
        for _ in range(100):
            if session.status()['state'] == 'live': break
            time.sleep(.02)
        self.assertFalse(session.status()['model_ready'])
        self.assertTrue(session.status()['has_frame'])
        fut.set_result(FakePredictor())
        for _ in range(100):
            st = session.status()
            if st['result']: break
            time.sleep(.02)
        self.assertTrue(st['model_ready'])
        self.assertEqual(st['result']['original']['class_name'], 'fixture')
        self.assertEqual((st['result']['frame_width'], st['result']['frame_height']), (16, 12))
        session.stop()

    # Kiểm tra API nạp trước model và tài nguyên trang live.
    def test_warmup_endpoint_and_live_page_assets(self):
        client = TestClient(api.app)
        page = client.get('/')
        self.assertEqual(page.status_code, 200)
        self.assertIn('id="live-youtube-overlay"', page.text)
        self.assertIn('id="live-source-video"', page.text)
        fake_future = Future()
        fake_future.set_result(FakePredictor())
        with patch.object(api, 'validate_model_ready', return_value=api.ROOT/'models/best.pt'), \
             patch.object(api, '_cached_predictor', return_value=None), \
             patch.object(api, '_start_predictor_future', return_value=fake_future) as starter:
            res = client.post('/api/live/warmup', json={'model': 'animals18_detect'})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json(), {'ready': False})
            starter.assert_called_once_with('animals18_detect')


if __name__=='__main__': unittest.main()
