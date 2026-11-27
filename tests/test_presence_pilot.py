import importlib.util
from pathlib import Path
import tempfile
import unittest
import pandas as pd

SPEC=importlib.util.spec_from_file_location('presence_pilot',Path(__file__).resolve().parents[1]/'kaggle_job/prepare_presence_pilot.py')
PILOT=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(PILOT)


class PresencePilotTests(unittest.TestCase):
    # Kiểm tra lọc riêng train và mẫu đánh giá cố định.
    def test_train_only_filter_and_fixed_independent_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'data/manifests').mkdir(parents=True);(root/'results/dataset').mkdir(parents=True)
            rows=[];scores=[]
            for class_id in range(31):
                name='background' if class_id==0 else f'class_{class_id:02d}'
                for split,n in [('train',801),('val',121),('test',21)]:
                    for i in range(n):
                        ident=f'{split}-{class_id}-{i}'
                        rows.append(dict(id=ident,sha256=ident,raw_sha256=ident,dhash=ident,camera=f'{split}-{class_id}',seq=ident,group_id=ident,class_slug=name,split=split,decision='',candidate_order=i,local_name=ident+'.jpg'))
                        scores.append(dict(id=ident,md_source='fixture',md_animal_max=0 if class_id==0 else 0.9,md_other_max=0,md_error='',md_detections_present=True))
            pd.DataFrame(rows).to_csv(root/'data/manifests/review.csv',index=False)
            table=pd.DataFrame(scores);table.to_csv(root/'results/dataset/precomputed_presence_audit.csv',index=False)
            selected,classes,_=PILOT.select(root)
            self.assertEqual(selected.pilot_role.value_counts().to_dict(),{'weak_train':24800,'weak_val':3100,'review_sample':1240})
            self.assertEqual(len(classes),31)
            before=set(selected[selected.pilot_role=='review_sample'].id)
            table.loc[table.id.str.startswith(('val-','test-')),'md_animal_max']=0.01
            table.to_csv(root/'results/dataset/precomputed_presence_audit.csv',index=False)
            selected,_,_=PILOT.select(root)
            self.assertEqual(before,set(selected[selected.pilot_role=='review_sample'].id))


if __name__=='__main__':unittest.main()
