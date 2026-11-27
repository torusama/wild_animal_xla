import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from wildtrack.classification.model import Predictor, build_model


class ConvnextCheckpointTests(unittest.TestCase):
    # Kiểm tra lưu và nạp lại đầu phân lớp Unknown.
    def test_exported_unknown_head_roundtrip(self):
        torch.set_num_threads(2)
        model=build_model(19,architecture='convnext_tiny').eval()
        with torch.no_grad():
            model.classifier[2].weight.zero_()
            model.classifier[2].bias.zero_()
            model.classifier[2].bias[18]=10
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'candidate.pt'
            torch.save(dict(architecture='convnext_tiny',transform='letterbox224-imagenet-v1',
                            class_to_idx=dict({f'species_{i}':i for i in range(18)},unknown=18),model=model.state_dict()),path)
            p=Predictor(path,device='cpu')
            result=p.predict(np.zeros((180,320,3),dtype=np.uint8))
            self.assertEqual(result['class_name'],'Unknown')
            self.assertTrue(result['is_unknown'])
            self.assertEqual(len(result['probabilities']),19)
            self.assertGreater(result['confidence'],99)
            images=[np.full((120+i*10,100,3),i*80,dtype=np.uint8) for i in range(3)]
            batched=p.predict_batch(images,batch_size=2)
            self.assertEqual(len(batched),3)
            for image,actual in zip(images,batched):
                single=p.predict(image)
                np.testing.assert_allclose(actual['probabilities'],single['probabilities'],rtol=1e-5,atol=1e-6)
                self.assertEqual(actual['class_name'],single['class_name'])
            self.assertEqual(p.predict_batch([]),[])


if __name__=='__main__':unittest.main()
