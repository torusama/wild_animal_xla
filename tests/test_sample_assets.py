"""Check the locally bundled demos can actually be displayed and played."""
import json
import unittest
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / 'web'


class SampleAssetsTests(unittest.TestCase):
    # Kiểm tra manifest, ảnh mẫu và khả năng đọc video.
    def test_manifest_and_media(self):
        items=json.loads((ROOT/'samples/manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(len({x['id'] for x in items}),len(items))
        self.assertGreaterEqual(sum(x['type']=='image' for x in items),16)
        self.assertGreaterEqual(sum(x['type']=='video' for x in items),8)
        for item in items:
            with self.subTest(sample=item['id']):
                self.assertTrue(item['source'].startswith('https://commons.wikimedia.org/'))
                self.assertTrue(item['author'] and item['license'])
                for field in ('file','poster'):
                    path=ROOT/item[field].lstrip('/')
                    self.assertTrue(path.is_file(),path)
                    if field=='poster' or item['type']=='image':
                        with Image.open(path) as image:image.verify()
                if item['type']=='video':
                    cap=cv2.VideoCapture(str(ROOT/item['file'].lstrip('/')))
                    try:
                        self.assertTrue(cap.isOpened())
                        self.assertTrue(cap.read()[0])
                        fps=cap.get(cv2.CAP_PROP_FPS)
                        self.assertGreater(fps,0)
                        self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps,6,delta=.2)
                    finally:cap.release()


if __name__=='__main__':unittest.main()
