"""Evaluate a frozen model/settings on one Hooktheory split, with common metrics."""
import argparse
import gzip
import json
from pathlib import Path
import pickle
import time

import torch
import numpy as np

from harmonizer.data import load_or_build_split,HarmonizationDataset,collate_harmonization_batch
from harmonizer.decoding import evaluate_model_on_songs
from harmonizer.harmonize_cli import load_checkpoint_model
from harmonizer.structured_decode import evaluate_structured,fit_transition_prior,fit_key_prior,StructuredDecodeConfig
from .metrics import evaluate
from .train import save_json
from .data import load_study_split
from .quarter import load_quarter_split,project_predictions,TIME_UNIT


@torch.no_grad()
def evaluate_advanced(model,songs,device,batch_size=32,steps=16):
    from harmonizer.advanced_decode import decode_masked_ensemble_batch
    order=sorted(range(len(songs)),key=lambda i:songs[i]['T'])
    ds=HarmonizationDataset([songs[i] for i in order],max_mel_len=max(s['T'] for s in songs)+2,
        chord_stride=model.cfg.chord_stride,augment_transpose=False,random_crop=False)
    result=[None]*len(songs)
    for st in range(0,len(ds),batch_size):
        items=[ds[i] for i in range(st,min(st+batch_size,len(ds)))]
        batch={k:v.to(device) for k,v in collate_harmonization_batch(items).items()}
        for k in set(batch)-{'mel_pc','mel_prev_iv','mel_next_iv','scalar_feats','meter_ids',
                             'mel_pad_mask','chord_pad_mask'}:
            batch[k]=torch.zeros_like(batch[k])
        pred,_=decode_masked_ensemble_batch([model],[1.],batch,num_steps=steps,
            conf_mode='root_prob',refine_rounds=2,use_viterbi=False,deglitch=True)
        for j,row in enumerate(pred):result[order[st+j]]=row
        if st==0 or (st//batch_size)%max(1,256//batch_size)==0:
            print(f'Advanced decoding: {st+len(items)}/{len(ds)} songs',flush=True)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True); p.add_argument('--split',choices=['valid','test'],required=True)
    p.add_argument('--out',required=True); p.add_argument('--config'); p.add_argument('--local',action='store_true')
    p.add_argument('--steps',type=int,default=12); p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--decoding',choices=['iterative','advanced'],default='iterative')
    args=p.parse_args(); torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model,arch,cfg=load_checkpoint_model(args.checkpoint,device)
    quarter=model.data_time_unit==TIME_UNIT
    loader=load_quarter_split if quarter else load_study_split if model.data_time_unit=='notated_beat' else load_or_build_split
    songs=loader(args.split,data_path='data/Hooktheory.json.gz',cache_dir='cache/study')
    start=time.monotonic()
    if arch in ('equiharm_structured','equiharm_packed','equiharm_quarter'):
        config=StructuredDecodeConfig(**json.loads(Path(args.config).read_text())) if args.config else StructuredDecodeConfig()
        train=load_quarter_split('train') if quarter else load_or_build_split('train',data_path='data/Hooktheory.json.gz',cache_dir='cache/study')
        prior=fit_transition_prior(train)
        key_prior=fit_key_prior(train)
        pred=evaluate_structured(model,songs,device=device,batch_size=args.batch_size,
                                 cfg=config,prior=prior,local=args.local,key_prior=key_prior)
        decoder=config.to_dict()
    elif args.decoding=='advanced':
        pred=evaluate_advanced(model,songs,device,args.batch_size,args.steps)
        decoder=dict(algorithm='advanced',steps=args.steps,confidence='root_prob',refine_rounds=2)
    else:
        pred,_=evaluate_model_on_songs(model,songs,model_type='masked',chord_stride=cfg['chord_stride'],
            max_mel_len=max(s['T'] for s in songs)+2,batch_size=args.batch_size,device=device,
            num_masked_steps=args.steps)
        decoder=dict(algorithm='iterative',steps=args.steps)
    seconds=time.monotonic()-start
    stride=cfg['chord_stride']
    if quarter:
        songs=load_study_split(args.split,data_path='data/Hooktheory.json.gz',cache_dir='cache/study')
        pred=project_predictions(songs,pred);stride=1
    m,rows=evaluate(songs,pred,stride=stride)
    with gzip.open('data/Hooktheory.json.gz','rt') as f: raw=json.load(f)
    result=dict(checkpoint=args.checkpoint,split=args.split,arch=arch,config=cfg,decoder=decoder,
                ensemble_members=getattr(model,'ensemble_members',1),
                n_params=sum(x.numel() for x in model.parameters()),inference_seconds=seconds,prediction_stride=stride,
                metrics=m,songs=[dict(song_id=s['song_id'],artist=raw[s['song_id']]['hooktheory']['artist'],**r)
                                 for s,r in zip(songs,rows)])
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    save_json(out,result)
    with out.with_suffix('.predictions.pkl').open('wb') as f:
        pickle.dump(dict(song_ids=[s['song_id'] for s in songs],predictions=pred),f)
    print(json.dumps({k:v for k,v in result.items() if k!='songs'},indent=2),flush=True)


if __name__=='__main__': main()
