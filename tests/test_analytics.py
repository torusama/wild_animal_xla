import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

import wildtrack.api as api
from wildtrack.analytics import AnalysisStore, observations_csv


# Tạo dự đoán giả lập dùng trong kiểm thử.
def prediction(label='lion',confidence=90,status='classified'):
    return dict(class_name=label,confidence=confidence,status=status,inference_ms=12.,probabilities=[.9,.1],detections=[])


class AnalyticsTests(unittest.TestCase):
    # Chuẩn bị dữ liệu và môi trường tạm cho kiểm thử.
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'stats.sqlite3';self.store=AnalysisStore(self.path)

    # Kiểm tra lưu lịch sử, loại trùng và tách hai nhánh xử lý.
    def test_persists_deduplicates_and_separates_branches(self):
        run=self.store.start('image','example.jpg','current',{})
        self.store.record(run,0,'original',prediction())
        self.store.record(run,0,'original',prediction('tiger'))
        self.store.record(run,0,'processed',prediction('tiger',95))
        self.store.finish(run)
        other=AnalysisStore(self.path);data=other.summary()
        self.assertEqual(data['totals']['samples'],1)
        self.assertEqual(data['labels'],[dict(label='lion',count=1)])
        self.assertEqual(data['comparison']['changed'],1)
        self.assertEqual(data['comparison']['confidence_delta'],5)
        self.assertEqual(other.summary(branch='all')['totals']['samples'],2)

    # Kiểm tra mẫu từ chối không bị tính thành dự đoán loài đúng.
    def test_abstentions_are_not_accuracy_or_confident_species(self):
        run=self.store.start('live','camera','v1',{})
        self.store.record(run,0,'original',prediction())
        self.store.record(run,1,'original',prediction('Unknown',99,'uncertain'))
        self.store.record(run,2,'original',prediction('No animal',0,'no_detection'))
        data=self.store.summary('live')
        self.assertEqual(data['totals']['mean_confidence'],90)
        self.assertEqual(data['totals']['unknown'],1)
        self.assertEqual(data['totals']['no_detection'],1)
        self.assertNotIn('accuracy',data['totals'])
        self.assertEqual(sum(data['confidence_histogram']['counts']),1)

    # Kiểm tra không mất dự đoán khi nhiều luồng cùng ghi.
    def test_concurrent_live_observations_are_not_lost(self):
        run=self.store.start('live','camera','v1',{})
        errors=[]
        # Ghi dữ liệu giả lập để kiểm tra luồng lưu file.
        def write(i):
            try:self.store.record(run,i,'original',prediction())
            except Exception as exc:errors.append(exc)
        threads=[threading.Thread(target=write,args=(i,)) for i in range(16)]
        for t in threads:t.start()
        for t in threads:t.join()
        self.assertEqual(errors,[])
        self.assertEqual(self.store.summary()['totals']['samples'],16)

    # Kiểm tra dữ liệu xuất đủ trường và an toàn khi mở bảng tính.
    def test_exports_include_full_payload_and_escape_spreadsheet_strings(self):
        run=self.store.start('video','=HYPERLINK("bad")','v1',{})
        self.store.record(run,1,'original',prediction(),2.5)
        data=self.store.export();self.assertEqual(data['observations'][0]['payload']['probabilities'],[.9,.1])
        self.assertIn("'=HYPERLINK",observations_csv(data))
        with self.assertRaises(ValueError):self.store.summary(kind="' OR 1=1")

    # Kiểm tra khởi động lại giữ dự đoán của phiên bị gián đoạn.
    def test_restart_marks_incomplete_runs_without_losing_predictions(self):
        run=self.store.start('video','interrupted.mp4','v1',{})
        self.store.record(run,1,'original',prediction())
        self.store.recover_interrupted()
        data=AnalysisStore(self.path).summary()
        self.assertEqual(data['runs'][0]['state'],'interrupted')
        self.assertIsNotNone(data['runs'][0]['finished_at'])
        self.assertEqual(data['totals']['samples'],1)

    # Kiểm tra API lưu và xuất đúng lần phân tích ảnh.
    def test_image_api_saves_real_request_and_exports_scope(self):
        class Predictor:
            classes=['lion','tiger']
            # Dự đoán nhãn và xác suất cho một ảnh.
            def predict(self,image):return prediction()
        root=Path(self.temp.name)
        stream=io.BytesIO();Image.new('RGB',(8,8)).save(stream,format='PNG')
        with patch.object(api,'ROOT',root),patch.object(api,'get_predictor',return_value=Predictor()):
            client=TestClient(api.app)
            response=client.post('/api/image',files={'file':('x.png',stream.getvalue(),'image/png')},data={'mode':'combined'})
            self.assertEqual(response.status_code,200,response.text)
            run=response.json()['analysis_run_id']
            data=client.get('/api/analytics',params={'kind':'image','run_id':run}).json()
            self.assertEqual(data['totals']['samples'],1)
            self.assertEqual(data['comparison']['pairs'],1)
            self.assertEqual(data['runs'][0]['state'],'complete')
            export=client.get('/api/analytics/export',params={'run_id':run,'branch':'all','format':'json'})
            self.assertEqual(len(export.json()['observations']),2)
            self.assertIn('attachment',export.headers['content-disposition'])
            self.assertEqual(client.get('/api/analytics?kind=invalid').status_code,400)
            self.assertEqual(client.get('/api/analytics?days=-1').status_code,422)


if __name__=='__main__':unittest.main()
