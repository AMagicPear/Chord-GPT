"""Capacity comparison with paired artist and training-seed uncertainty."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .metrics import aggregate
from .train import save_json


def paired_seeds(a,b,reps=4000,seed=2026):
    """Resample shared training seeds, then shared artist clusters.

    Report the mean of each seed's micro metric, rather than treating the
    predictions from several trained networks as independent test examples.
    Three seeds give only a preliminary estimate of training variability.
    """
    shared=sorted(set(a)&set(b))
    assert shared
    first=a[shared[0]]['songs']
    ids=[r['song_id'] for r in first]
    artists=[r['artist'] for r in first]
    names=sorted(set(artists)); index={v:i for i,v in enumerate(names)}
    keys=[k for k in first[0] if k not in ('song_id','artist')]
    arrays=[]
    for family in [a,b]:
        values=np.zeros((len(shared),len(names),len(keys)),np.float64)
        for si,s in enumerate(shared):
            rows=family[s]['songs']
            assert [r['song_id'] for r in rows]==ids
            assert [r['artist'] for r in rows]==artists
            for row in rows:values[si,index[row['artist']]]+=[row[k] for k in keys]
        arrays.append(values)
    def mean(values,seeds,clusters):
        rows=[aggregate([dict(zip(keys,values[s,clusters].sum(0)))]) for s in seeds]
        return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    all_seeds=np.arange(len(shared)); all_clusters=np.arange(len(names))
    point=[mean(x,all_seeds,all_clusters) for x in arrays]
    samples={k:[] for k in point[0]}; rng=np.random.default_rng(seed)
    for _ in range(reps):
        ss=rng.integers(len(shared),size=len(shared))
        aa=rng.integers(len(names),size=len(names))
        ma,mb=[mean(x,ss,aa) for x in arrays]
        for k in samples:samples[k].append(mb[k]-ma[k])
    return dict(seeds=shared,n_artists=len(names),n_songs=len(ids),
        differences={k:dict(delta=point[1][k]-point[0][k],
            ci95=np.quantile(v,[.025,.975]).tolist()) for k,v in samples.items()})


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',default='runs/study')
    p.add_argument('--out',required=True);p.add_argument('--reps',type=int,default=4000)
    args=p.parse_args(); widths={}
    for path in Path(args.runs).glob('masked_d*/deployment_valid.json'):
        meta=json.loads((path.parent/'meta.json').read_text())
        widths.setdefault(meta['args']['width'],{})[meta['args']['seed']]=json.loads(path.read_text())
    result={f'{a}_vs_{b}':paired_seeds(widths[a],widths[b],args.reps)
            for a,b in itertools.combinations(sorted(widths),2)}
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    save_json(out,result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
