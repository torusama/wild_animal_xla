import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from wildtrack.model_assets import ensure_models


class ModelDownloadTests(unittest.TestCase):
    # Chuẩn bị dữ liệu và môi trường tạm cho kiểm thử.
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root/'configs').mkdir(); (self.root/'models').mkdir()
        self.contents = {'checkpoint':b'accepted-classifier','detector':b'accepted-detector'}
        self.selection = {'schema':1,'accepted':True,'version':'fixture', 'report':'models/acceptance.json',
                          'checkpoint':'models/classifier.pt','detector':'models/detection/detector.pt'}
        for role,content in self.contents.items():
            self.selection[role+'_sha256']=hashlib.sha256(content).hexdigest()
        (self.root/'models/scene_selection.json').write_text(json.dumps(self.selection))
        (self.root/'models/acceptance.json').write_text(json.dumps({'promotion_eligible':True,'checks':{'ok':True}}))
        self.config={'schema':1,'provider':'kaggle','dataset':'owner/public-models','version':3,
                     'files':{'checkpoint':'classifier.pt','detector':'detector.pt'}}
        self.write_config()
        self.calls=[]

    # Lưu cấu hình tải giả lập cho kiểm thử.
    def write_config(self):
        (self.root/'configs/model_download.json').write_text(json.dumps(self.config))

    # Tải các ảnh đã chọn và lưu tiến trình để tiếp tục.
    def download(self,handle,filename,folder):
        self.calls.append((handle,filename))
        role=next(role for role,name in self.config['files'].items() if name==filename)
        path=folder/filename;path.write_bytes(self.contents[role]);return path

    # Kiểm tra tải weights đúng version và dùng lại khi không có mạng.
    def test_restores_pinned_weights_then_runs_offline_without_redownload(self):
        self.assertEqual(ensure_models(self.root,download=self.download),['checkpoint','detector'])
        self.assertTrue(all(handle=='owner/public-models/versions/3' for handle,_ in self.calls))
        self.assertEqual(ensure_models(self.root,download=lambda *args:self.fail('Unexpected network call')),[])
        self.assertFalse(list((self.root/'models').rglob('.model-download-*')))

    # Kiểm tra chỉ tải detector đang thiếu.
    def test_only_missing_detector_downloads(self):
        (self.root/self.selection['checkpoint']).write_bytes(self.contents['checkpoint'])
        self.assertEqual(ensure_models(self.root,download=self.download),['detector'])
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.calls[0][1],'detector.pt')

    # Kiểm tra sai hash không ghi đè file và xóa bản tải dở.
    def test_wrong_hash_preserves_existing_file_and_removes_partial_download(self):
        target=self.root/self.selection['checkpoint'];target.write_bytes(b'old-weight')
        # Giả lập bản tải có hash sai.
        def broken(handle,name,folder):
            path=folder/name;path.write_bytes(b'wrong-weight');return path
        with self.assertRaises(RuntimeError) as error:
            ensure_models(self.root,download=broken)
        self.assertIn('SHA256 mismatch',str(error.exception.__cause__))
        self.assertEqual(target.read_bytes(),b'old-weight')
        self.assertFalse(list(target.parent.glob('.model-download-*')))

    # Kiểm tra tải gián đoạn vẫn giữ file hiện có.
    def test_interrupted_download_preserves_existing_file(self):
        target=self.root/self.selection['checkpoint'];target.write_bytes(b'old-weight')
        # Giả lập kết nối bị ngắt trong khi tải.
        def interrupted(handle,name,folder):
            (folder/name).write_bytes(b'partial');raise OSError('connection lost')
        with self.assertRaises(RuntimeError):ensure_models(self.root,download=interrupted)
        self.assertEqual(target.read_bytes(),b'old-weight')
        self.assertFalse(list(target.parent.glob('.model-download-*')))

    # Kiểm tra chế độ xác minh không tải mạng và chặn cấu hình sai.
    def test_check_only_never_downloads_and_invalid_config_is_rejected(self):
        with self.assertRaises(ValueError):ensure_models(self.root,download=lambda *args:self.fail('Unexpected network'),check_only=True)
        for value in ('../public-models','owner/public-models/versions/3',None):
            self.config['dataset']=value;self.write_config()
            with self.assertRaises(ValueError):ensure_models(self.root,download=self.download)
        self.config['dataset']='owner/public-models';self.config['files']['checkpoint']='../secret.pt';self.write_config()
        with self.assertRaises(ValueError):ensure_models(self.root,download=self.download)
        self.assertFalse(self.calls)


if __name__=='__main__':unittest.main()
