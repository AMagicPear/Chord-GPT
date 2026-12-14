"""Paired artist-cluster uncertainty for two frozen prediction runs."""
import argparse
import json
from pathlib import Path

from .metrics import paired_cluster_bootstrap
from .train import save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--a',required=True);p.add_argument('--b',required=True)
    p.add_argument('--out',required=True);p.add_argument('--reps',type=int,default=4000)
    args=p.parse_args();a=json.loads(Path(args.a).read_text());b=json.loads(Path(args.b).read_text())
    assert a['split']==b['split']
    assert [s['song_id'] for s in a['songs']]==[s['song_id'] for s in b['songs']]
    assert [s['artist'] for s in a['songs']]==[s['artist'] for s in b['songs']]
    def strip(rows): return [{k:v for k,v in r.items() if k not in ['song_id','artist']} for r in rows]
    result=dict(a=args.a,b=args.b,split=a['split'],n_songs=len(a['songs']),
        n_artists=len(set(s['artist'] for s in a['songs'])),reps=args.reps,
        differences=paired_cluster_bootstrap(strip(a['songs']),strip(b['songs']),
            [s['artist'] for s in a['songs']],reps=args.reps))
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True);save_json(out,result)
    labels=dict(root_acc='根音准确率',exact_acc='完整和弦准确率',chroma_f1='和弦音 F1',
                change_f1='实际切换 F1',change_f1_tol2='实际切换 F1 ±2',bass_acc='低音准确率')
    lines=['| 指标 | B − A（百分点） | 95% 艺人聚类区间 |','|---|---:|---:|']
    for key,label in labels.items():
        d=result['differences'][key];lo,hi=d['ci95']
        lines.append(f'| {label} | {d["delta"]*100:+.3f} | [{lo*100:+.3f}, {hi*100:+.3f}] |')
    out.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
