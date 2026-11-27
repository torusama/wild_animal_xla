"""Isolate running-statistic drift without any optimizer/weight updates."""
import json
import random
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import kaggle_job.train_context_pilot as context
from wildtrack.classification.model import Predictor


# Đánh giá ảnh hưởng của BatchNorm trên dữ liệu kiểm tra.
def main():
    torch.set_num_threads(4);torch.manual_seed(42);random.seed(42);np.random.seed(42)
    context.ROOT=ROOT/'data/openimages_context_20261126'
    rows=json.loads((context.ROOT/'manifest.json').read_text())
    p=Predictor(ROOT/'data/kaggle_context_20261126/baseline.pt',device='cpu')
    state={k:v.clone() for k,v in p.model.state_dict().items()}
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val']
    validation=DataLoader(context.Views(val,p.mapping,'tight'),batch_size=32)
    before=context.evaluate(p.model,validation,p.device)
    p.model.train()
    with torch.no_grad():
        for x,_ in DataLoader(context.Views(train,p.mapping,'train'),batch_size=32):p.model(x)
    after=context.evaluate(p.model,validation,p.device)
    changed=[k for k,v in p.model.state_dict().items() if not torch.equal(v,state[k])]
    assert all(k.endswith(('running_mean','running_var','num_batches_tracked')) for k in changed)
    p.model.load_state_dict(state)
    recovered=context.evaluate(p.model,validation,p.device)
    result=dict(before=before,after_bn_only_updates=after,after_restore=recovered,
                changed_buffer_count=len(changed),optimizer_steps=0,
                note='Diagnostic BN-only pass over train views, validation tight only. Not proof of every cause of the earlier regression.')
    out=ROOT/'results/live_model_audit_20261126/batchnorm_ablation.json'
    out.write_text(json.dumps(result,indent=2));print(result,flush=True)


if __name__=='__main__':main()
