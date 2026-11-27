import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from wildtrack.classification.selection import scene_assets,verify_scene_assets


class SelectionTests(unittest.TestCase):
    # Chuẩn bị dữ liệu và môi trường tạm cho kiểm thử.
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory();self.addCleanup(self.directory.cleanup)
        self.root=Path(self.directory.name);(self.root/'models').mkdir()

    # Tạo cấu hình model giả lập cho kiểm thử.
    def manifest(self,passed=True):
        for name in ('candidate.pt','detector.pt'):(self.root/name).write_bytes(name.encode())
        (self.root/'audit.json').write_text(json.dumps(dict(promotion_eligible=passed,checks=dict(external=passed))))
        selection=dict(schema=1,accepted=True,version='accepted-candidate',checkpoint='candidate.pt',detector='detector.pt',report='audit.json')
        for name in ('checkpoint','detector'):selection[name+'_sha256']=hashlib.sha256((self.root/selection[name]).read_bytes()).hexdigest()
        (self.root/'models/scene_selection.json').write_text(json.dumps(selection))

    # Kiểm tra weights thí nghiệm không tự trở thành model chính.
    def test_experimental_checkpoint_alone_does_not_activate(self):
        (self.root/'candidate.pt').write_bytes(b'candidate')
        self.assertEqual(scene_assets(self.root)['version'],'unconfigured')

    # Kiểm tra chọn model cần báo cáo đạt và weights đúng hash.
    def test_accepted_selection_requires_passing_report_and_weight_hashes(self):
        self.manifest();assets=scene_assets(self.root);verify_scene_assets(assets)
        self.assertEqual(assets['checkpoint'],(self.root/'candidate.pt').resolve())
        (self.root/'candidate.pt').write_bytes(b'different model')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):verify_scene_assets(assets)

    # Kiểm tra model đánh giá không đạt không được kích hoạt.
    def test_failed_evaluation_is_not_promoted(self):
        self.manifest(False)
        with self.assertRaisesRegex(ValueError,'acceptance'):scene_assets(self.root)


if __name__=='__main__':unittest.main()
