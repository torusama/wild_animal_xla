import importlib.util
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('crop_pilot', ROOT / 'kaggle_job/train_crop_pilot.py')
crop_pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crop_pilot)


class CropPilotTests(unittest.TestCase):
    # Kiểm tra crop từ box chuẩn hóa và giới hạn phần đệm.
    def test_crop_uses_normalized_bbox_and_clips_padding(self):
        image = Image.new('RGB', (200, 100), 'black')
        for x in range(50, 100):
            for y in range(20, 60):
                image.putpixel((x, y), (255, 0, 0))
        crop = crop_pilot.crop_image(image, (.25, .2, .25, .4), padding=0)
        self.assertEqual(crop.size, (50, 40))
        self.assertEqual(crop.getpixel((25, 20)), (255, 0, 0))
        edge = crop_pilot.crop_image(image, (0, 0, .2, .2), padding=.1)
        self.assertEqual(edge.size, (44, 22))

    # Kiểm tra cách xử lý validation khi thiếu bounding box.
    def test_validation_falls_back_when_box_missing(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'data/processed/val').mkdir(parents=True)
            Image.new('RGB', (32, 24), 'red').save(root / 'data/processed/val/frame.png')
            rows = [{'relative_path': 'val/frame.png', 'class_slug': 'lion', 'box': None}]
            whole = crop_pilot.PilotDataset(root, rows, {'lion': 0}, 'whole')[0]
            cropped = crop_pilot.PilotDataset(root, rows, {'lion': 0}, 'crop')[0]
            self.assertTrue(crop_pilot.torch.equal(whole[0], cropped[0]))
            self.assertEqual(whole[1:], cropped[1:])


if __name__ == '__main__':
    unittest.main()
