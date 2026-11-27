import tempfile
import unittest
from pathlib import Path
import zipfile

from kaggle_job.train_context_pilot import prepare_input


class ContextInputTests(unittest.TestCase):
    # Tạo cấu trúc dữ liệu giả lập cho trường hợp kiểm thử.
    def fixture(self, root):
        root.mkdir(parents=True)
        for name in ('manifest.json','classes.json','baseline.pt','summary.json',
                     'tight/train/lion/image.jpg','context/train/lion/image.jpg'):
            path=root/name;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(name.encode())

    # Kiểm tra sao chép dữ liệu Kaggle không sửa nguồn.
    def test_kaggle_extracted_mount_copies_without_changing_input(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'input/datasets/owner/dataset'
            self.fixture(source)
            output=root/'working/experiment'
            prepare_input(root/'input',output)
            for path in source.rglob('*'):
                if path.is_file():self.assertEqual(path.read_bytes(),(output/path.relative_to(source)).read_bytes())
            (output/'baseline.pt').write_bytes(b'changed')
            self.assertEqual((source/'baseline.pt').read_bytes(),b'baseline.pt')

    # Kiểm tra đọc archive và không ghi đè output đã có.
    def test_archive_input_and_existing_output_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root/'source');(root/'input').mkdir()
            archive=root/'input/context_bundle.zip'
            with zipfile.ZipFile(archive,'w') as z:
                for p in (root/'source').rglob('*'):
                    if p.is_file():z.write(p,p.relative_to(root/'source'))
            output=root/'output';prepare_input(root/'input',output)
            self.assertEqual((output/'baseline.pt').read_bytes(),b'baseline.pt')
            with self.assertRaises(FileExistsError):prepare_input(root/'input',output)

    # Kiểm tra lỗi rõ ràng khi thiếu hoặc có nhiều nguồn đầu vào.
    def test_missing_and_ambiguous_inputs_have_explicit_errors(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with self.assertRaisesRegex(ValueError,'found 0'):prepare_input(root/'input',root/'output')
            self.fixture(root/'input/first');self.fixture(root/'input/second')
            with self.assertRaisesRegex(ValueError,'found 2'):prepare_input(root/'input',root/'output')
            self.assertFalse((root/'output').exists())

    # Kiểm tra archive có đường dẫn nguy hiểm bị chặn trước khi ghi.
    def test_unsafe_archive_is_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'input').mkdir()
            with zipfile.ZipFile(root/'input/context_bundle.zip','w') as z:z.writestr('../escaped.txt','bad')
            with self.assertRaisesRegex(ValueError,'outside'):prepare_input(root/'input',root/'output')
            self.assertFalse((root/'output').exists())
            self.assertFalse((root/'escaped.txt').exists())


if __name__=='__main__':unittest.main()
