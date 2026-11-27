import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from fastapi.testclient import TestClient
import wildtrack.api as api
from wildtrack.sample_assets import ensure_samples


class SampleDownloadTests(unittest.TestCase):
    # Chuẩn bị dữ liệu và môi trường tạm cho kiểm thử.
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);(self.root/'configs').mkdir()
        self.content={'lion.jpg':b'fixture-image','lion-video.mp4':b'fixture-video'}
        self.bundle=self.root/'fixture.zip'
        self.config={'schema':1,'provider':'kaggle','dataset':'vtan2405/wildtrack-ai-lab03-demo-media','version':2,
                     'directory':'web-demo-media',
                     'files':{name:{'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()}
                              for name,content in self.content.items()}}
        self.write_bundle(self.content)
        self.calls=[]

    # Tạo gói media giả lập và metadata kiểm tra.
    def write_bundle(self,content):
        with zipfile.ZipFile(self.bundle,'w') as archive:
            for name,value in content.items():archive.writestr(name,value)
        self.write_config()

    # Lưu cấu hình tải giả lập cho kiểm thử.
    def write_config(self):
        (self.root/'configs/sample_download.json').write_text(json.dumps(self.config))

    # Tải các ảnh đã chọn và lưu tiến trình để tiếp tục.
    def download(self,handle,name,folder):
        self.calls.append((handle,name))
        path=folder/name;path.mkdir()
        with zipfile.ZipFile(self.bundle) as archive:
            for member in archive.namelist():
                target=path/member;target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(archive.read(member))
        return path

    # Kiểm tra tải media mẫu và dùng lại không cần mạng.
    def test_restores_media_and_reuses_offline_without_network(self):
        self.assertEqual(set(ensure_samples(self.root,download=self.download)),set(self.content))
        self.assertEqual(self.calls,[('vtan2405/wildtrack-ai-lab03-demo-media/versions/2','web-demo-media')])
        self.assertEqual(ensure_samples(self.root,download=lambda *a:self.fail('Unexpected network')),[])
        for name,value in self.content.items():self.assertEqual((self.root/'web/samples'/name).read_bytes(),value)
        self.assertFalse(list((self.root/'web/samples').glob('.sample-download-*')))

    # Kiểm tra chỉ khôi phục media bị hỏng hoặc còn thiếu.
    def test_redownload_restores_only_corrupt_or_missing_file(self):
        ensure_samples(self.root,download=self.download)
        image=self.root/'web/samples/lion.jpg';old_time=image.stat().st_mtime_ns
        (self.root/'web/samples/lion-video.mp4').write_bytes(b'corrupt')
        self.assertEqual(ensure_samples(self.root,download=self.download),['lion-video.mp4'])
        self.assertEqual(image.stat().st_mtime_ns,old_time)

    # Kiểm tra dữ liệu tải sai không ghi đè media hiện có.
    def test_bad_hash_or_unexpected_member_preserves_existing_media(self):
        destination=self.root/'web/samples';destination.mkdir(parents=True)
        (destination/'lion.jpg').write_bytes(b'keep-original')
        for content in ({**self.content,'extra.txt':b'extra'},
                        {**self.content,'lion-video.mp4':b'wrong-content'}):
            with self.subTest(content=list(content)):
                self.write_bundle(content)
                with self.assertRaises(RuntimeError):ensure_samples(self.root,download=self.download)
                self.assertEqual((destination/'lion.jpg').read_bytes(),b'keep-original')
                self.assertFalse((destination/'lion-video.mp4').exists())
                self.assertFalse(list(destination.glob('.sample-download-*')))

    # Kiểm tra xác minh và đường dẫn sai không gọi tải mạng.
    def test_check_only_and_invalid_paths_do_not_download(self):
        with self.assertRaises(ValueError):ensure_samples(self.root,download=self.download,check_only=True)
        self.config['files']['../outside.jpg']=self.config['files'].pop('lion.jpg');self.write_config()
        with self.assertRaises(ValueError):ensure_samples(self.root,download=self.download)
        self.assertFalse(self.calls)

    # Kiểm tra startup chuẩn bị model và media trước khi phục vụ.
    def test_api_startup_restores_model_and_media_before_serving(self):
        (self.root/'configs/model_download.json').write_text('{}')
        with patch.object(api,'ROOT',self.root),patch.object(api,'ensure_models') as models,patch.object(api,'ensure_samples') as media:
            with TestClient(api.app) as client:
                self.assertEqual(client.get('/api/dev-version').status_code,200)
                models.assert_called_once_with(self.root)
                media.assert_called_once_with(self.root)


if __name__=='__main__':unittest.main()
