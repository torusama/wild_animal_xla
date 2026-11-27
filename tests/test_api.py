import base64
import io
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image
import wildtrack.api as api


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for path in ('models','data/manifests','data/staging','data/video_jobs','results/dataset'):
            (self.root/path).mkdir(parents=True,exist_ok=True)
        self.patch = patch.object(api,'ROOT',self.root)
        self.patch.start()
        self.client = TestClient(api.app)

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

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
        self.assertEqual(self.client.post('/api/image',files=files,data={'mode':'combined'}).status_code,409)
        self.assertEqual(self.client.post('/api/image',files=files,data={'config':'{"median":2}'}).status_code,400)

    def test_filtered_detection_reuses_boxes_but_reclassifies_edited_pixels(self):
        class DetectionPredictor:
            classes=['giraffe','dolphin']
            def __init__(self):
                self.predict_calls=0
                self.reference_calls=[]
            def _prediction(self,class_id,class_name,detections):
                return dict(class_id=class_id,class_name=class_name,confidence=90.,
                            probabilities=[1.-class_id,class_id],inference_ms=1.,detections=detections)
            def predict(self,image):
                self.predict_calls+=1
                return self._prediction(0,'giraffe',[dict(
                    box=[5,5,20,20],detector_confidence=.9,status='classified',
                    class_id=0,class_name='giraffe',confidence=90.)])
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

    def test_unreviewed_checkpoint_does_not_activate(self):
        experiment=self.root/'results/experiment';experiment.mkdir(parents=True)
        (experiment/'best.pt').write_bytes(b'unreviewed')
        self.assertFalse(self.client.get('/api/status').json()['model_ready'])
        self.assertEqual(api.checkpoint_path('wildtrack'),self.root/'models/wildtrack-vision.pt')

    def test_analytics_has_empty_persistent_history_not_legacy_model_data(self):
        data=self.client.get('/api/analytics').json()
        self.assertEqual(data['totals']['samples'],0)
        self.assertEqual(data['runs'],[])
        self.assertNotIn('pilot_history',data)

    def test_development_version_tracks_asset_changes_only_when_enabled(self):
        with patch.dict('os.environ',{'WILDTRACK_DEV_RELOAD':'1'}):
            web=self.root/'web';web.mkdir()
            css=web/'style.css';css.write_text('initial',encoding='utf-8')
            first=self.client.get('/api/dev-version').json()
            css.write_text('updated',encoding='utf-8')
            second=self.client.get('/api/dev-version').json()
            self.assertTrue(first['enabled'])
            self.assertNotEqual(first['version'],second['version'])
        with patch.dict('os.environ',{'WILDTRACK_DEV_RELOAD':'0'}):
            self.assertEqual(self.client.get('/api/dev-version').json(),{'enabled':False})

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


if __name__=='__main__': unittest.main()
