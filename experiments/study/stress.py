"""Controlled 6/4 -> 6/8 notation-transfer robustness on a chosen held-out split."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from harmonizer.harmonize_cli import load_checkpoint_model
from harmonizer.structured_decode import StructuredDecodeConfig,evaluate_structured,fit_transition_prior,fit_key_prior
from .data import load_study_split,transfer_compound_meter,rebar_compound_notation
from .metrics import evaluate
from .train import save_json
from .quarter import load_quarter_split,encode_quarter_song,compound_payload,project_predictions,TIME_UNIT
from harmonizer.metrics import _boundary_f1,upsample_predictions_to_16th


def notation_agreement(original,changed):
    """Compare paths on the source grid, independent of reference harmonies."""
    n=exact=root=tp=pred=gt=0
    for a,b in zip(original,changed):
        assert len(a)==len(b)
        n+=len(a);exact+=int((a==b).sum())
        ar=np.where(a<312,a//26,12);br=np.where(b<312,b//26,12)
        root+=int((ar==br).sum())
        aa=np.r_[0,a[1:]!=a[:-1]];bb=np.r_[0,b[1:]!=b[:-1]]
        x,y,z=_boundary_f1(aa,bb,2);tp+=x;pred+=y;gt+=z
    return dict(frames=n,exact_agreement=exact/max(1,n),root_agreement=root/max(1,n),
                change_agreement_f1_tol2=2*tp/max(1,pred+gt))


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True)
    p.add_argument('--split',choices=['valid','test'],default='valid');p.add_argument('--config')
    p.add_argument('--out-dir',required=True);args=p.parse_args();torch.set_num_threads(4)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model,arch,cfg=load_checkpoint_model(args.checkpoint,dev);assert arch in ('equiharm_structured','equiharm_packed','equiharm_quarter')
    quarter=model.data_time_unit==TIME_UNIT
    songs=load_study_split(args.split,data_path='data/Hooktheory.json.gz',cache_dir='cache/study')
    songs=[s for s in songs if len(s['meters'])==1 and float(s['meters'][0].get('beat',0))==0 and
           (s['meters'][0]['beats_per_bar'],s['meters'][0]['beat_unit'])==(6,4)]
    train=load_quarter_split('train') if quarter else load_study_split('train',data_path='data/Hooktheory.json.gz',cache_dir='cache/study')
    prior=fit_transition_prior(train);kp=fit_key_prior(train)
    decoder=StructuredDecodeConfig(**json.loads(Path(args.config).read_text())) if args.config else StructuredDecodeConfig()
    with gzip.open('data/Hooktheory.json.gz','rt') as f:raw=json.load(f)
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
    variants=[('original_6_4',songs,2),
        ('transferred_6_8',[transfer_compound_meter(s) for s in songs],2),
        ('rebarred_6_8_common_clock',[rebar_compound_notation(s['song_id'],raw[s['song_id']]) for s in songs],1)]
    paths={}
    for variant,items,stride in variants:
        inputs=items
        if quarter:
            payloads=[raw[s['song_id']] for s in songs]
            if variant!='original_6_4':payloads=[compound_payload(p,rebar=variant.startswith('rebarred')) for p in payloads]
            inputs=[encode_quarter_song(s['song_id'],p) for s,p in zip(songs,payloads)]
        preds=evaluate_structured(model,inputs,device=dev,cfg=decoder,prior=prior,key_prior=kp)
        # Doubling native time and then predicting at stride two gives one
        # output per original source frame. Score on the source clock so the
        # boundary tolerance has identical physical duration in all variants.
        reference=songs if stride==1 else items
        if quarter:
            preds=project_predictions(items,preds)
            if stride==1:
                preds=[dict(chord_id=p['chord_id'][::2],chord_bass=p['chord_bass'][::2],
                    chord_onset=p['chord_onset'].reshape(-1,2).max(-1)) for p in preds]
            stride=1
        if stride==1:
            assert all(len(p['chord_id'])==s['T'] for s,p in zip(songs,preds))
        m,rows=evaluate(reference,preds,stride)
        paths[variant]=[upsample_predictions_to_16th(p['chord_id'],p['chord_bass'],
            p['chord_onset'],s['T'],stride)[0] for s,p in zip(reference,preds)]
        result=dict(split=args.split,variant=variant,checkpoint=args.checkpoint,decoder=decoder.to_dict(),
            evaluation_clock='source_6_4' if variant.startswith('rebarred') else 'native',
            metrics=m,songs=[dict(song_id=s['song_id'],artist=raw[s['song_id']]['hooktheory']['artist'],**r)
                             for s,r in zip(items,rows)])
        save_json(out/(variant+'.json'),result)
        print(variant,{k:m[k] for k in ['root_acc','exact_acc','change_f1','change_f1_tol2']},flush=True)
    agreement={name:notation_agreement(paths['original_6_4'],path)
               for name,path in paths.items() if name!='original_6_4'}
    save_json(out/'notation_agreement.json',dict(split=args.split,n_songs=len(songs),
        checkpoint=args.checkpoint,decoder=decoder.to_dict(),variants=agreement))


if __name__=='__main__':main()
