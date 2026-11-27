import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
from PIL import Image


class PackageTests(unittest.TestCase):
    # Kiểm tra chỉ đóng gói ảnh đã được chấp nhận.
    def test_reviewed_package_and_rejection_of_unreviewed_image(self):
        repo=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'data_root';out=Path(tmp)/'package'
            for path in ['configs','data/manifests','results/dataset','docs/dataset_sources','src/wildtrack']:
                (root/path).mkdir(parents=True)
            (root/'src/wildtrack/__init__.py').write_text('')
            (root/'docs/dataset_sources/sources.json').write_text('{}')
            (root/'docs/dataset_sources/license.html').write_text('fixture')
            (root/'configs/classes.json').write_text(json.dumps({'class_to_idx':{'background':0,'lion':1}}))
            records=[];reviews=[]
            for i,(split,cls) in enumerate((s,c) for s in ['train','val','test'] for c in ['background','lion']):
                rel=f'{split}/{cls}/{i}.jpg';path=root/'data/processed'/rel;path.parent.mkdir(parents=True,exist_ok=True)
                Image.new('RGB',(128,128),(i*30,20,5)).save(path)
                digest=hashlib.sha256(path.read_bytes()).hexdigest()
                records.append(dict(id=str(i),sha256=digest,raw_sha256=digest,dhash=str(i),camera=f'camera{i}',group_id=f'group{i}',split=split,relative_path=rel,class_slug=cls,class_index={'background':0,'lion':1}[cls]))
                reviews.append(dict(id=str(i),sha256=digest,decision='accept'))
            # Ghi các dòng dữ liệu thành bảng CSV.
            def write_rows(name,rows):
                with (root/'data/manifests'/name).open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
            write_rows('final_manifest.csv',records);write_rows('review.csv',reviews)
            (root/'results/dataset/final_summary.json').write_text(json.dumps({'images':6,'classes':2,'review':'manual accept only'}))
            command=[sys.executable,str(repo/'kaggle_job/prepare.py'),'--root',str(root),'--output',str(out),'--owner','fixture']
            result=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            with zipfile.ZipFile(out/'dataset/wildtrack-reviewed-bundle.zip') as bundle:
                self.assertEqual(sum(name.startswith('data/processed/') for name in bundle.namelist()),6)
            meta=json.loads((out/'kernel/kernel-metadata.json').read_text())
            self.assertTrue(meta['is_private'] and meta['enable_gpu'])
            reviews[0]['decision']='';write_rows('review.csv',reviews)
            command[command.index(str(out))]=str(out.with_name('rejected'))
            rejected=subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(rejected.returncode,0)
            self.assertIn('lack matching manual acceptance',rejected.stderr)


if __name__=='__main__': unittest.main()
