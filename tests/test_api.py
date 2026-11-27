import base64
import hashlib
import io
import os
import tempfile
import time
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image
import wildtrack.api as api


class ApiTests(unittest.TestCase):
    # Chuẩn bị dữ liệu và môi trường tạm cho kiểm thử.
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for path in ('models','data/manifests','data/staging','data/video_jobs','results/dataset'):
            (self.root/path).mkdir(parents=True,exist_ok=True)
        self.patch = patch.object(api,'ROOT',self.root)
        self.patch.start()
        self.client = TestClient(api.app)

    # Dọn môi trường tạm sau khi kiểm thử.
    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    # Kiểm tra xử lý ảnh và lỗi khi chưa có checkpoint.
    def test_image_processing_and_missing_checkpoint(self):
        image = io.BytesIO()
        Image.new('RGB',(8,6),(50,30,10)).save(image,format='PNG')
        files={'file':('image.png',image.getvalue(),'image/png')}
        response=self.client.post('/api/image',files=files,data={'config':'{"brightness":20}'})
        self.assertEqual(response.status_code,200)
        result=response.json()
        processed=Image.open(io.BytesIO(base64.b64decode(result['processed'].split(',')[1])))
        self.assertEqual(processed.getpixel((0,0)),(70,50,30))
        self.assertEqual(result['predictions'],{})
        self.assertIsNone(result['analysis_run_id'])
        self.assertEqual(self.client.get('/api/analytics?kind=image').json()['totals']['runs'],0)
        self.assertEqual(self.client.post('/api/image',files=files,data={'mode':'combined'}).status_code,409)
        self.assertEqual(self.client.post('/api/image',files=files,data={'config':'{"median":2}'}).status_code,400)

    # Kiểm tra filter sai kiểu bị chặn trước khi tạo tác vụ nền.
    def test_invalid_filter_types_are_rejected_before_background_jobs(self):
        image=io.BytesIO();Image.new('RGB',(4,4)).save(image,format='PNG')
        for config in ('{"brightness":"20"}','{"saturation":null}',
                       '{"rotation":NaN}','{"equalize":"false"}','{"median":2}'):
            with self.subTest(config=config):
                response=self.client.post('/api/image',files={'file':('image.png',image.getvalue(),'image/png')},data={'config':config})
                self.assertEqual(response.status_code,400)
                response=self.client.post('/api/video',files={'file':('video.mp4',b'invalid','video/mp4')},data={'config':config})
                self.assertEqual(response.status_code,400)

    # Kiểm tra giữ box và phân loại lại pixel đã chỉnh màu.
    def test_filtered_detection_reuses_boxes_but_reclassifies_edited_pixels(self):
        class DetectionPredictor:
            classes=['giraffe','dolphin']
            # Khởi tạo dữ liệu và cấu hình cho đối tượng.
            def __init__(self):
                self.predict_calls=0
                self.reference_calls=[]
            # Tạo kết quả dự đoán giả lập có bounding box.
            def _prediction(self,class_id,class_name,detections):
                return dict(class_id=class_id,class_name=class_name,confidence=90.,
                            probabilities=[1.-class_id,class_id],inference_ms=1.,detections=detections)
            # Dự đoán nhãn và xác suất cho một ảnh.
            def predict(self,image):
                self.predict_calls+=1
                return self._prediction(0,'giraffe',[dict(
                    box=[5,5,20,20],detector_confidence=.9,status='classified',
                    class_id=0,class_name='giraffe',confidence=90.)])
            # Phân loại các vùng động vật đã được xác định.
            def predict_with_proposals(self,image,proposals):
                self.reference_calls.append((image.copy(),proposals))
                detections=[dict(proposals[0],status='classified',class_id=1,
                                 class_name='dolphin',confidence=90.)]
                return self._prediction(1,'dolphin',detections)

        image=io.BytesIO()
        Image.new('RGB',(40,30),(50,100,150)).save(image,format='PNG')
        file_bytes=image.getvalue()
        predictor=DetectionPredictor()
        with patch.object(api,'get_predictor',return_value=predictor):
            response=self.client.post('/api/image',
                files={'file':('image.png',file_bytes,'image/png')},
                data={'mode':'combined','config':'{"brightness":30}'})
            self.assertEqual(response.status_code,200)
            result=response.json()
            self.assertEqual(result['predictions']['processed']['class_name'],'dolphin')
            self.assertEqual(predictor.predict_calls,1)
            self.assertEqual(len(predictor.reference_calls),1)
            edited,proposals=predictor.reference_calls[0]
            self.assertEqual(edited[0,0].tolist(),[80,130,180])
            self.assertEqual(proposals[0]['box'],[5,5,20,20])

            response=self.client.post('/api/image',
                files={'file':('image.png',file_bytes,'image/png')},
                data={'mode':'combined','config':'{"rotation":10}'})
            self.assertEqual(response.status_code,200)
            self.assertEqual(predictor.predict_calls,3)
            self.assertEqual(len(predictor.reference_calls),1)

    # Kiểm tra canvas cố định giữ kích thước frame.
    def test_fixed_canvas_keeps_selected_live_frame_dimensions(self):
        image=io.BytesIO()
        Image.new('RGB',(40,30),(80,100,120)).save(image,format='PNG')
        files={'file':('image.png',image.getvalue(),'image/png')}
        response=self.client.post('/api/image',files=files,data={'config':'{"resize":0.5}', 'fixed_canvas':'true'})
        self.assertEqual(response.status_code,200)
        processed=Image.open(io.BytesIO(base64.b64decode(response.json()['processed'].split(',')[1])))
        self.assertEqual(processed.size,(40,30))
        response=self.client.post('/api/image',files=files,data={'config':'{"resize":0.5}'})
        processed=Image.open(io.BytesIO(base64.b64decode(response.json()['processed'].split(',')[1])))
        self.assertEqual(processed.size,(20,15))

    # Kiểm tra review đúng hash và không sửa các dòng khác.
    def test_review_validates_hash_and_preserves_other_rows(self):
        rows=[dict(id='first',sha256='a'*64,class_slug='lion',split='test',decision='',review_note='',local_name='a.jpg'),dict(id='second',sha256='b'*64,class_slug='lion',split='test',decision='accept',review_note='old',local_name='b.jpg')]
        pd.DataFrame(rows).to_csv(self.root/'data/manifests/review.csv',index=False)
        response=self.client.get('/api/review?species=lion&split=test')
        self.assertEqual(len(response.json()['items']),1)
        self.assertEqual(self.client.post('/api/review',json=[dict(id='first',sha256='bad',decision='accept')]).status_code,409)
        self.assertEqual(self.client.post('/api/review',json=[dict(id='first',sha256='a'*64,decision='reject',note='blur')]).status_code,200)
        saved=pd.read_csv(self.root/'data/manifests/review.csv',keep_default_na=False)
        self.assertEqual(saved.decision.tolist(),['reject','accept'])
        self.assertEqual(saved.review_note.tolist(),['blur','old'])

    # Kiểm tra chỉ khôi phục nguồn đúng hash và dùng lại cache.
    def test_review_restores_only_matching_source_and_uses_cache(self):
        raw=io.BytesIO();Image.new('RGB',(640,400),(24,70,38)).save(raw,format='JPEG')
        raw=raw.getvalue()
        image=Image.open(io.BytesIO(raw)).convert('RGB');image.thumbnail((512,512),Image.Resampling.LANCZOS)
        output=io.BytesIO();image.save(output,format='JPEG',quality=90);expected=output.getvalue()
        sha=hashlib.sha256(expected).hexdigest()
        row=dict(id='source',sha256=sha,raw_sha256=hashlib.sha256(raw).hexdigest(),file_name='cam/frame.jpg',local_name='cached.jpg',class_slug='lion',split='test',decision='',review_note='')
        pd.DataFrame([row]).to_csv(self.root/'data/manifests/review.csv',index=False)
        class Response:
            # Trả nguồn HTTP giả lập khi mở context.
            def __enter__(self):return self
            # Kết thúc context HTTP giả lập.
            def __exit__(self,*args):pass
            # Giả lập phản hồi HTTP thành công.
            def raise_for_status(self):pass
            # Phát các khối dữ liệu HTTP giả lập.
            def iter_content(self,size):yield raw
        with patch('requests.get',return_value=Response()) as fetch:
            result=self.client.get('/api/review/image/'+sha)
            self.assertEqual(result.status_code,200);self.assertEqual(result.content,expected)
            self.assertEqual(self.client.get('/api/review/image/'+sha).content,expected)
            self.assertEqual(fetch.call_count,1)
        (self.root/'data/staging/cached.jpg').unlink()
        row['raw_sha256']='a'*64
        pd.DataFrame([row]).to_csv(self.root/'data/manifests/review.csv',index=False)
        with patch('requests.get',return_value=Response()):
            self.assertEqual(self.client.get('/api/review/image/'+sha).status_code,503)
        self.assertFalse((self.root/'data/staging/cached.jpg').exists())

    # Kiểm tra mẫu review được lọc theo định danh và hash hiện tại.
    def test_fixed_review_sample_filters_by_id_and_current_hash(self):
        rows=[dict(id='first',sha256='a'*64,class_slug='lion',split='test',decision='',review_note='',local_name='a.jpg'),dict(id='second',sha256='b'*64,class_slug='lion',split='test',decision='accept',review_note='old',local_name='b.jpg')]
        pd.DataFrame(rows).to_csv(self.root/'data/manifests/review.csv',index=False)
        sample=self.root/'data/kaggle_presence_pilot_20261124';sample.mkdir(parents=True)
        pd.DataFrame([{'id':'first','sha256':'a'*64}]).to_csv(sample/'fixed_review_sample.csv',index=False)
        response=self.client.get('/api/review?species=lion&split=test&scope=sample')
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()['total'],1)
        self.assertEqual([x['id'] for x in response.json()['items']],['first'])
        self.assertTrue(self.client.get('/api/status').json()['review_sample_ready'])
        pd.DataFrame([{'id':'first','sha256':'wrong'}]).to_csv(sample/'fixed_review_sample.csv',index=False)
        self.assertEqual(self.client.get('/api/review?scope=sample').status_code,409)

    # Kiểm tra API chỉ cho chọn model hiện tại.
    def test_only_current_model_is_exposed(self):
        current=self.root/'models/wildtrack-vision.pt';current.write_bytes(b'fixture')
        detector=self.root/'models/detection/MDV6-yolov10-e-1280.pt';detector.parent.mkdir();detector.write_bytes(b'fixture')
        status=self.client.get('/api/status').json()
        self.assertEqual(status['model_id'],'wildtrack')
        self.assertEqual(status['model_name'],'WildTrack Vision')
        self.assertEqual(api.checkpoint_path('wildtrack'),current)
        self.assertNotIn('pilot_ready',status)
        for name in ('pilot','pilot50','official','animals18','animals18_detect','../../unknown'):
            with self.assertRaises(api.HTTPException):api.checkpoint_path(name)

    # Kiểm tra checkpoint chưa chấp nhận không tự được sử dụng.
    def test_unreviewed_checkpoint_does_not_activate(self):
        experiment=self.root/'results/experiment';experiment.mkdir(parents=True)
        (experiment/'best.pt').write_bytes(b'unreviewed')
        self.assertFalse(self.client.get('/api/status').json()['model_ready'])
        self.assertEqual(api.checkpoint_path('wildtrack'),self.root/'models/wildtrack-vision.pt')

    # Kiểm tra lịch sử mới không lẫn dữ liệu model cũ.
    def test_analytics_has_empty_persistent_history_not_legacy_model_data(self):
        data=self.client.get('/api/analytics').json()
        self.assertEqual(data['totals']['samples'],0)
        self.assertEqual(data['runs'],[])
        self.assertNotIn('pilot_history',data)

    # Kiểm tra theo dõi giao diện chỉ bật ở chế độ phát triển.
    def test_development_version_tracks_asset_changes_only_when_enabled(self):
        with patch.dict('os.environ',{'WILDTRACK_DEV_RELOAD':'1'}):
            web=self.root/'web';web.mkdir()
            css=web/'style.css';css.write_text('initial',encoding='utf-8')
            first=self.client.get('/api/dev-version').json()
            css.write_text('updated',encoding='utf-8')
            updated=css.stat().st_mtime_ns+2_000_000_000
            os.utime(css,ns=(updated,updated))
            second=self.client.get('/api/dev-version').json()
            self.assertTrue(first['enabled'])
            self.assertNotEqual(first['version'],second['version'])
        with patch.dict('os.environ',{'WILDTRACK_DEV_RELOAD':'0'}):
            self.assertEqual(self.client.get('/api/dev-version').json(),{'enabled':False})

    # Kiểm tra tác vụ video hoàn tất và tải được MP4.
    def test_video_job_completes_and_downloads(self):
        source=self.root/'sample.mp4'
        writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),10,(64,48))
        self.assertTrue(writer.isOpened())
        for i in range(12):writer.write(np.full((48,64,3),i*10,dtype=np.uint8))
        writer.release()
        with source.open('rb') as f:
            response=self.client.post('/api/video',files={'file':('sample.mp4',f,'video/mp4')})
        self.assertEqual(response.status_code,200)
        ident=response.json()['id']
        for _ in range(100):
            status=self.client.get('/api/video/'+ident).json()
            if status['state']!='running':break
            time.sleep(.05)
        self.assertEqual(status['state'],'complete',status)
        self.assertEqual(status['progress']['frames'],12)
        self.assertEqual(self.client.get('/api/video/'+ident+'/download').status_code,200)

    # Kiểm tra tạo job ngay và báo kết quả từng frame khi model sẵn sàng.
    def test_classified_video_returns_job_before_model_ready_and_reports_each_frame(self):
        class FakePredictor:
            classes=['lion']
            # Dự đoán nhãn và xác suất cho một ảnh.
            def predict(self,image):
                return dict(class_id=0,class_name='lion',confidence=90.,probabilities=[1.],status='classified',inference_ms=1.)
        source=self.root/'classified.mp4'
        writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),10,(64,48))
        for _ in range(3):writer.write(np.zeros((48,64,3),dtype=np.uint8))
        writer.release()
        future=Future()
        with patch.object(api,'_start_predictor_future',return_value=future):
            with source.open('rb') as f:
                response=self.client.post('/api/video',files={'file':('sample.mp4',f,'video/mp4')},data={'classify':'true','stride':'1'})
            self.assertEqual(response.status_code,200)
            ident=response.json()['id'];run_id=response.json()['analysis_run_id']
            self.assertEqual(self.client.get('/api/video/'+ident).json()['progress']['phase'],'loading_model')
            future.set_result(FakePredictor())
            for _ in range(100):
                status=self.client.get('/api/video/'+ident).json()
                if status['state']!='running':break
                time.sleep(.05)
            self.assertEqual(status['state'],'complete',status)
            self.assertEqual(status['progress']['frame_index'],2)
            self.assertEqual(status['progress']['predictions']['original']['class_name'],'lion')
            self.assertEqual(self.client.get('/api/analytics',params={'kind':'video','run_id':run_id}).json()['totals']['samples'],3)

    # Kiểm tra phiên video lưu thời điểm frame và đóng đúng cách.
    def test_video_playback_session_records_positions_and_closes(self):
        class FakePredictor:
            classes=['lion']
            # Khởi tạo dữ liệu và cấu hình cho đối tượng.
            def __init__(self):self.calls=0
            # Dự đoán nhãn và xác suất cho một ảnh.
            def predict(self,image):
                self.calls+=1
                return dict(class_id=0,class_name='lion',confidence=90.,probabilities=[1.],status='classified',inference_ms=1.,detections=[])
        predictor=FakePredictor();future=Future();future.set_result(predictor)
        image=io.BytesIO();Image.new('RGB',(32,24),(50,30,10)).save(image,format='JPEG')
        with patch.object(api,'_start_predictor_future',return_value=future):
            started=self.client.post('/api/video-session',json={'filename':'lion.mp4','model':'wildtrack'}).json()
            ident=started['id'];run_id=started['analysis_run_id']
            for position in (0.2,1.5):
                response=self.client.post(f'/api/video-session/{ident}/frame',files={'file':('frame.jpg',image.getvalue(),'image/jpeg')},data={'position':str(position)})
                self.assertEqual(response.status_code,200,response.text)
                self.assertEqual(response.json()['original']['class_name'],'lion')
                self.assertEqual(response.json()['video_time'],position)
            result=self.client.get('/api/analytics',params={'kind':'video','run_id':run_id}).json()
            self.assertEqual(result['totals']['samples'],2)
            self.assertEqual([row['position'] for row in result['series']],[0.2,1.5])
            self.assertEqual(predictor.calls,2)
            self.assertEqual(self.client.get('/api/analytics',params={'kind':'video','branch':'processed','run_id':run_id}).json()['totals']['samples'],0)
            response=self.client.post(f'/api/video-session/{ident}/frame/0/processed',data={'config':'{"brightness":20}'})
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(response.json()['prediction']['class_name'],'lion')
            self.assertEqual(predictor.calls,3)
            response=self.client.post(f'/api/video-session/{ident}/frame/0/processed',data={'config':'{"brightness":30}'})
            self.assertEqual(response.status_code,200)
            processed=self.client.get('/api/analytics/export',params={'kind':'video','branch':'processed','run_id':run_id}).json()['observations']
            self.assertEqual(len(processed),1)
            self.assertEqual(processed[0]['payload']['filter_config']['brightness'],30)
            # A selected frame remains usable after it leaves the recent-frame cache.
            api.video_sessions[ident]['frames'].clear()
            response=self.client.post(f'/api/video-session/{ident}/frame/0/processed',files={'file':('frame.jpg',image.getvalue(),'image/jpeg')},data={'config':'{}'})
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(self.client.post(f'/api/video-session/{ident}/stop').status_code,200)
            self.assertEqual(self.client.post(f'/api/video-session/{ident}/frame',files={'file':('frame.jpg',image.getvalue(),'image/jpeg')},data={'position':'2'}).status_code,404)


if __name__=='__main__': unittest.main()
