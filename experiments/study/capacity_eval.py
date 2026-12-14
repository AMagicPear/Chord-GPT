"""Freeze a run's deployment checkpoint using full VALID, never TEST."""
import argparse
import gzip
import json
from pathlib import Path

import torch

from harmonizer.harmonize_cli import load_checkpoint_model
from .data import load_study_split
from .evaluate import evaluate_advanced
from .metrics import evaluate
from .summarize import score
from .train import save_json


def select_cached(root):
    candidates=[]
    for name in ['best.pt','last.pt']:
        ck=torch.load(root/name,map_location='cpu',weights_only=False)
        epoch=ck['epoch'];del ck
        if any(x['epoch']==epoch for x in candidates):continue
        path=root/(name.removesuffix('.pt')+'_deployment_valid.json')
        result=json.loads(path.read_text())
        assert result['epoch']==epoch, 'Cached evaluation does not match checkpoint'
        result['selection_score']=score(result['metrics'])
        result['selection_metric']='chroma40_majmin30_exact20_actual_change_tol2_10'
        save_json(path,result)
        candidates.append(dict(checkpoint=name,epoch=epoch,score=result['selection_score']))
    winner=max(candidates,key=lambda x:x['score'])
    ck=torch.load(root/winner['checkpoint'],map_location='cpu',weights_only=False)
    compact={k:ck[k] for k in ['arch','config','epoch','step','data_time_unit','model_state_dict']}
    compact.update(best_score=winner['score'],selection_protocol='full_VALID_advanced16_rootprob_refine2_actual_change')
    torch.save(compact,root/'selected.pt')
    result=json.loads((root/(winner['checkpoint'].removesuffix('.pt')+'_deployment_valid.json')).read_text())
    save_json(root/'deployment_valid.json',result)
    save_json(root/'deployment_selection.json',dict(candidates=candidates,best_score=winner['score'],
        selection_metric=result['selection_metric']))
    print(root.name,'SELECTED',winner,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--cached',action='store_true')
    args=p.parse_args();torch.set_num_threads(4)
    root=Path(args.run_dir);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.cached:
        select_cached(root)
        return
    songs=load_study_split('valid',data_path='data/Hooktheory.json.gz',cache_dir='cache/study')
    with gzip.open('data/Hooktheory.json.gz','rt') as f:raw=json.load(f)
    seen=set()
    for name in ['best.pt','last.pt']:
        path=root/name
        ck=torch.load(path,map_location='cpu',weights_only=False)
        if ck['epoch'] in seen:continue
        seen.add(ck['epoch'])
        model,arch,cfg=load_checkpoint_model(path,dev);assert arch=='equiharm_masked'
        pred=evaluate_advanced(model,songs,dev,args.batch_size,16)
        m,rows=evaluate(songs,pred,cfg['chord_stride']);selection=score(m)
        result=dict(split='valid',arch=arch,checkpoint=str(path),epoch=ck['epoch'],
            n_params=sum(p.numel() for p in model.parameters()),decoder=dict(algorithm='advanced',
            steps=16,confidence='root_prob',refine_rounds=2),selection_score=selection,metrics=m,
            songs=[dict(song_id=s['song_id'],artist=raw[s['song_id']]['hooktheory']['artist'],**r)
                   for s,r in zip(songs,rows)])
        save_json(root/(name.removesuffix('.pt')+'_deployment_valid.json'),result)
        del model,ck
        if dev.type=='cuda':torch.cuda.empty_cache()
        print(root.name,name,result['epoch'],selection,flush=True)
    select_cached(root)


if __name__=='__main__':main()
