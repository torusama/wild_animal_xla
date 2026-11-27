"""The finalizer must reject unreviewed data and preserve merged-label provenance."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import numpy as np
import pandas as pd
from PIL import Image


class FinalizeTests(unittest.TestCase):
    def test_manual_review_gate_and_lion_source_mapping(self):
        root=Path(__file__).resolve().parents[1]
        notebook=json.loads((root/'notebooks/prepare_dataset.ipynb').read_text(encoding='utf-8'))
        source=next(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code' and 'def finalize_dataset()' in ''.join(c['source']))
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            env={'pd':pd,'np':np,'json':json,'shutil':shutil,'Image':Image,'tqdm':lambda x,**kw:x,'display':lambda x:None}
            for name in ['STAGE','FINAL','MAN','OUT','CFG']:
                env[name]=base/name;env[name].mkdir()
            env.update(REVIEW=env['MAN']/'review.csv',PLAN_PATH=env['MAN']/'download_plan.csv',QUOTA={'train':1,'val':1,'test':1},N_ANIMALS=1,MIN_FREE_BYTES=0,SEED=42,META_URL='fixture',fingerprint={'sha256':'fixture'},CLASS_SOURCES={0:[0],1000:[68,69,70]},SOURCE_NAMES={0:'empty',68:'lioncub',69:'lionfemale',70:'lionmale'})
            env['file_sha256']=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
            env['audit']=pd.DataFrame({'category_id':[0,1000],'name':['empty','lion']})
            plan=[];logs=[]
            for i,(split,category) in enumerate((s,c) for s in env['QUOTA'] for c in [0,1000]):
                name=f'{i}.jpg';Image.fromarray(np.full((128,128,3),i*30,dtype=np.uint8)).save(env['STAGE']/name)
                sha=env['file_sha256'](env['STAGE']/name)
                plan.append(dict(id=str(i),category_id=category,source_category_id=69 if category else 0,class_slug='lion' if category else 'background',camera=f'camera{i}',seq=f'seq{i}',group_id=f'seq{i}',split=split,local_name=name,candidate_order=0))
                logs.append(dict(id=str(i),sha256=sha,raw_sha256=sha,dhash=str(i),status='ok',error=''))
            pd.DataFrame(plan).to_csv(env['PLAN_PATH'],index=False)
            review=pd.DataFrame([dict(id=x['id'],sha256=x['sha256'],decision='',review_note='') for x in logs])
            review.to_csv(env['REVIEW'],index=False)
            env['read_log']=lambda:{x['id']:x for x in logs}
            exec(source.split('\nif FINALIZE:')[0],env)
            with self.assertRaises(RuntimeError): env['finalize_dataset']()
            self.assertFalse(list(env['FINAL'].rglob('*.jpg')))
            review['decision']='accept';review.to_csv(env['REVIEW'],index=False)
            env['finalize_dataset']()
            mapping=json.loads((env['CFG']/'classes.json').read_text())
            lion=next(c for c in mapping['classes'] if c['slug']=='lion')
            self.assertEqual(lion['source_ids'],[68,69,70])
            self.assertEqual(len(list(env['FINAL'].rglob('*.jpg'))),6)
            saved=pd.read_csv(env['MAN']/'final_manifest.csv')
            self.assertTrue('source_category_id' in saved.columns)


if __name__=='__main__': unittest.main()
