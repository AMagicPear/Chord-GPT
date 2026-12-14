"""Frozen five-model EquiHarm production baseline, with shared metrics."""
import argparse
import gzip
import json
import pickle
from pathlib import Path
import time

import torch

from harmonizer.data import load_or_build_split,HarmonizationDataset,collate_harmonization_batch
from harmonizer.harmonize_cli import load_checkpoint_model
from harmonizer.advanced_decode import decode_masked_ensemble_batch,get_ar_marginal_logprobs_batch
from .metrics import evaluate
from .train import save_json


def main():
    p=argparse.ArgumentParser(); p.add_argument('--split',choices=['valid','test'],required=True)
    p.add_argument('--out',required=True); p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--checkpoint-dir',default='checkpoints/equiharm')
    args=p.parse_args(); torch.set_num_threads(4)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); root=Path(args.checkpoint_dir)
    names=['equiharm_masked_v1_d96.pt','equiharm_masked_v2_d128.pt',
           'equiharm_masked_v2_aug_d128.pt','equiharm_masked_v2_wide_d160.pt']
    models=[load_checkpoint_model(root/n,dev)[0] for n in names]
    ar=load_checkpoint_model(root/'equiharm_ar_v2_d128.pt',dev)[0]
    songs=load_or_build_split(args.split,data_path='data/Hooktheory.json.gz',cache_dir='cache/study')
    order=sorted(range(len(songs)),key=lambda i:songs[i]['T'])
    ds=HarmonizationDataset([songs[i] for i in order],max_mel_len=max(s['T'] for s in songs)+2,
                            chord_stride=2,augment_transpose=False,random_crop=False)
    preds=[None]*len(songs); start=time.monotonic()
    with torch.inference_mode():
        for st in range(0,len(ds),args.batch_size):
            items=[ds[i] for i in range(st,min(st+args.batch_size,len(ds)))]
            batch={k:v.to(dev) for k,v in collate_harmonization_batch(items).items()}
            # The reference labels are discarded. The legacy API only needs a
            # correctly sized placeholder chord array to allocate predictions.
            for key in ['chord_id','chord_bass','chord_onset','chord_action','key_tonic','key_mode',
                        'chord_root','chord_qual','chord_chroma','prev_hold_len']:
                if key in batch: batch[key]=torch.zeros_like(batch[key])
            prior,_=get_ar_marginal_logprobs_batch([ar],[1.],batch,onset_bias=.35)
            result,_=decode_masked_ensemble_batch(models,[1.3,1.3,1.3,1.1],batch,
                num_steps=16,conf_mode='root_prob',refine_rounds=2,use_viterbi=False,
                deglitch=True,prior_chord_logp=prior,prior_weight=.15)
            for j,r in enumerate(result): preds[order[st+j]]=r
            if st%160==0: print(f'{st+len(items)}/{len(ds)} {time.monotonic()-start:.1f}s',flush=True)
    seconds=time.monotonic()-start; metrics,rows=evaluate(songs,preds,stride=2)
    with gzip.open('data/Hooktheory.json.gz','rt') as f: raw=json.load(f)
    result=dict(split=args.split,arch='EquiHarm_CLI_5',
        n_params=sum(p.numel() for m in models+[ar] for p in m.parameters()),inference_seconds=seconds,
        metrics=metrics,songs=[dict(song_id=s['song_id'],artist=raw[s['song_id']]['hooktheory']['artist'],**r)
                             for s,r in zip(songs,rows)])
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True); save_json(out,result)
    with out.with_suffix('.predictions.pkl').open('wb') as f:
        pickle.dump(dict(song_ids=[s['song_id'] for s in songs],predictions=preds),f)
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__': main()
