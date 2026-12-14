"""Assemble the predeclared equal-seed ensemble, then calibrate on VALID only."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

from harmonizer.harmonize_cli import load_checkpoint_model
from harmonizer.models.equiharm_ensemble import EquiHarmStructuredEnsemble
from .export import sha256
from .train import save_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--members',nargs='+',required=True)
    p.add_argument('--out-dir',default='runs/study/structured96_ensemble')
    p.add_argument('--wait',action='store_true');p.add_argument('--jobs',type=int,default=12)
    args=p.parse_args();torch.set_num_threads(4)
    if len(args.members)<2:p.error('Use at least two independently trained members')
    roots=[Path('runs/study')/name for name in args.members]
    while not all((root/'valid_full_metrics.json').exists() for root in roots):
        if not args.wait:raise RuntimeError('Finish every member before assembling the ensemble')
        time.sleep(15)
    models=[];sources=[]
    for root in roots:
        checkpoint=root/'best.pt'
        model,arch,cfg=load_checkpoint_model(checkpoint,torch.device('cpu'))
        assert arch=='equiharm_structured' and getattr(model,'ensemble_members',1)==1
        models.append(model)
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        sources.append(dict(run=root.name,checkpoint=str(checkpoint),epoch=ck['epoch'],sha256=sha256(checkpoint)))
        del ck
    model=EquiHarmStructuredEnsemble(models).eval()
    root=Path(args.out_dir);root.mkdir(parents=True,exist_ok=True)
    checkpoint=root/'best.pt'
    if checkpoint.exists():
        previous=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if previous['source_members']!=sources:raise ValueError('Existing ensemble has different members')
        del previous
    else:
        ck=dict(arch='equiharm_structured',config=model.cfg.to_dict(),epoch=None,step=None,best_score=None,
            data_time_unit=model.data_time_unit,ensemble_members=model.ensemble_members,
            ensemble_weights=model.ensemble_weights,source_members=sources,model_state_dict=model.state_dict())
        torch.save(ck,root/'best.tmp');(root/'best.tmp').replace(checkpoint)
        save_json(root/'meta.json',dict(args=dict(arch='structured_ensemble',width=model.cfg.d_fiber,seed=None,epochs=0),
            n_params=sum(p.numel() for p in model.parameters()),source_members=sources,
            ensemble_weights=model.ensemble_weights,selection='Equal weights fixed before TEST; decoder tuned on VALID'))
    print('ASSEMBLED',json.dumps(sources),flush=True)
    def run(module,*options):
        subprocess.run([sys.executable,'-u','-m','experiments.study.'+module,*map(str,options)],check=True)
    raw=root/'uncalibrated_valid.json'
    if not raw.exists():run('evaluate','--checkpoint',checkpoint,'--split','valid','--out',raw,'--batch-size',8)
    save_json(root/'valid_full_metrics.json',json.loads(raw.read_text())['metrics'])
    run('postprocess','--kind','structured','--jobs',args.jobs,root.name)
    print('ENSEMBLE DONE',root,flush=True)


if __name__=='__main__':main()
