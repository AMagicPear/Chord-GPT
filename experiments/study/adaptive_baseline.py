"""Evaluate the unchanged user's Adaptive archive using the common vocabulary."""
import argparse
import gzip
import json
import pickle
from pathlib import Path
import sys
import time

import numpy as np
import torch

from harmonizer.data import load_or_build_split
from harmonizer.vocab import CANONICAL_QUALITIES
from .metrics import evaluate
from .train import save_json


def main():
    p=argparse.ArgumentParser(); p.add_argument('--split',choices=['valid','test'],required=True)
    p.add_argument('--baseline-dir',default='cache/study/adaptive_baseline')
    p.add_argument('--out',required=True); p.add_argument('--batch-size',type=int,default=32)
    args=p.parse_args(); sys.path.insert(0,str(Path(args.baseline_dir).resolve()))
    from arranger.data import features,SHAPES,Q
    from arranger.decode import load,predict,ensemble,decode,MODELS,WEIGHTS_MIX
    from arranger.pulse import paired,scale_notes
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    nets=[load(name).to(device) for name in MODELS]
    songs=load_or_build_split(args.split,data_path='data/Hooktheory.json.gz',cache_dir='cache/study')
    with gzip.open('data/Hooktheory.json.gz','rt') as f: raw=json.load(f)
    mapping=[]
    canonical={tuple(q.pcs):q.id for q in CANONICAL_QUALITIES}
    for gaps in SHAPES.values():
        pcs=tuple(sorted(set(np.cumsum(gaps)%12)-{0}))
        mapping.append(canonical.get(pcs,-1))
    mapping=np.array(mapping)
    rows=[]
    for s in songs:
        ann=raw[s['song_id']]['annotations']; n=s['T']; notes=ann['melody']; meters=ann['meters']
        scale=2 if paired(notes,meters,n) else 1
        if scale==2: notes=scale_notes(notes,.5); n=(n+1)//2
        x,base=features(notes,meters,n)
        rows.append(dict(x=x.astype(np.float16).astype(np.float32),base=base,frames=n,scale=scale))
    preds=[None]*len(songs)
    # The original bidirectional LSTMs are not packed. Padding a shorter song
    # would change its backward context, so batch only exactly equal lengths.
    groups={}
    for i,row in enumerate(rows): groups.setdefault(len(row['x']),[]).append(i)
    batches=[ids[st:st+args.batch_size] for _,ids in sorted(groups.items())
             for st in range(0,len(ids),args.batch_size)]
    start=time.monotonic()
    with torch.inference_mode():
        for idx in batches:
            length=len(rows[idx[0]]['x'])
            x=np.zeros((len(idx),length,rows[0]['x'].shape[-1]),np.float32)
            for b,i in enumerate(idx): x[b,:len(rows[i]['x'])]=rows[i]['x']
            tensor=torch.from_numpy(x).to(device)
            out=ensemble([predict(net,tensor) for net in nets],WEIGHTS_MIX)
            arrays=[v.cpu().numpy() for v in out]
            for b,i in enumerate(idx):
                row=rows[i]; n=row['frames']; steps=len(row['x'])
                labels=decode([v[b,:steps].copy() for v in arrays],n,
                    row['x'][:,:48].reshape(-1,12)[:n],closure=.35 if row['scale']==2 else 0.)
                active=labels<12*Q
                cid=np.full(n,312,np.int16)
                qualities=mapping[labels[active]%Q]
                assert (qualities>=0).all(), 'Unmapped playable quality'
                cid[active]=((labels[active]//Q+row['base'])%12)*26+qualities
                cid=np.repeat(cid,row['scale'])[:songs[i]['T']]
                onset=np.zeros_like(cid,np.int8); onset[0]=cid[0]<312
                onset[1:]=((cid[1:]!=cid[:-1])&(cid[1:]<312))
                # Reproduce the archive's MIDI renderer: attacks on meter bar
                # boundaries, two bars when the pulse classifier pairs 6/8.
                meters=raw[songs[i]['song_id']]['annotations']['meters']
                for mi,meter in enumerate(meters):
                    a=round(meter['beat']*4)
                    end=round(meters[mi+1]['beat']*4) if mi+1<len(meters) else len(cid)
                    period=4*meter['beats_per_bar']*(2 if row['scale']==2 else 1)
                    for t in range(a,min(len(cid),end),int(period)):
                        if cid[t]<312: onset[t]=1
                preds[i]=dict(chord_id=cid,chord_bass=np.where(cid<312,cid//26,12),chord_onset=onset)
    seconds=time.monotonic()-start
    metrics,counts=evaluate(songs,preds,stride=1)
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    result=dict(split=args.split,arch='Adaptive_archive',n_params=sum(p.numel() for net in nets for p in net.parameters()),
        inference_seconds=seconds,metrics=metrics,songs=[dict(song_id=s['song_id'],
        artist=raw[s['song_id']]['hooktheory']['artist'],**c) for s,c in zip(songs,counts)])
    save_json(out,result)
    with out.with_suffix('.predictions.pkl').open('wb') as f:
        pickle.dump(dict(song_ids=[s['song_id'] for s in songs],predictions=preds),f)
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__': main()
