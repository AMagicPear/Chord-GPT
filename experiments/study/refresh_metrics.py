"""Recompute common metrics from frozen predictions, without neural inference."""
import argparse
import json
import pickle
from pathlib import Path

from harmonizer.data import load_or_build_split
from .metrics import evaluate
from .train import save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('results',nargs='+');args=p.parse_args()
    for name in args.results:
        out=Path(name); result=json.loads(out.read_text())
        with out.with_suffix('.predictions.pkl').open('rb') as f: stored=pickle.load(f)
        songs=load_or_build_split(result['split'],data_path='data/Hooktheory.json.gz',cache_dir='cache/study')
        assert [s['song_id'] for s in songs]==stored['song_ids']
        stride=result.get('prediction_stride',1 if result['arch']=='Adaptive_archive' else 2)
        metrics,rows=evaluate(songs,stored['predictions'],stride)
        result['metrics']=metrics
        result['songs']=[dict(song_id=old['song_id'],artist=old['artist'],**r)
                         for old,r in zip(result['songs'],rows)]
        result['metric_time_unit']='notated_beat'
        save_json(out,result)
        print(out,{k:metrics[k] for k in ['root_acc','exact_acc','change_f1','pred_chords_per_bar']},flush=True)


if __name__=='__main__':main()
