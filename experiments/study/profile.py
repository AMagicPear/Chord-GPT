"""CPU batch-one generation latency with resident weights and common inputs."""
import argparse
from datetime import datetime,timezone
import json
import platform
from pathlib import Path
import sys
import time

import mido
import numpy as np
import torch

from harmonizer.advanced_decode import decode_masked_ensemble_batch,get_ar_marginal_logprobs_batch
from harmonizer.data import midi_to_melody_grid,encode_melody_to_grid
from harmonizer.harmonize_cli import build_inference_batch,load_checkpoint_model
from harmonizer.structured_decode import StructuredDecodeConfig,decode_structured_batch
from harmonizer.timebase import midi_grid_to_notated
from .train import save_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bundle',required=True);p.add_argument('--capacity-checkpoint')
    p.add_argument('--adaptive-dir',default='cache/study/adaptive_baseline')
    p.add_argument('--equiharm-dir',default='checkpoints/equiharm')
    p.add_argument('--threads',type=int,default=4);p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--out',required=True);p.add_argument('midis',nargs='+')
    p.add_argument('--models',nargs='+',choices=['adaptive','equiharm_cli_5','structured','capacity'],
                   help='Profile selected generators; default is every available generator')
    args=p.parse_args();torch.set_num_threads(args.threads)
    dev=torch.device('cpu');root=Path(args.equiharm_dir);bundle=Path(args.bundle)
    sys.path.insert(0,str(Path(args.adaptive_dir).resolve()))
    from arranger.decode import load,MODELS,WEIGHTS_MIX,predict,ensemble,decode
    from arranger.data import features
    from arranger.midi import read_melody
    from arranger.pulse import paired,scale_notes
    adaptive=[load(n) for n in MODELS]
    old=[load_checkpoint_model(root/name,dev)[0] for name in [
        'equiharm_masked_v1_d96.pt','equiharm_masked_v2_d128.pt',
        'equiharm_masked_v2_aug_d128.pt','equiharm_masked_v2_wide_d160.pt']]
    ar=load_checkpoint_model(root/'equiharm_ar_v2_d128.pt',dev)[0]
    model=load_checkpoint_model(bundle/'model.pt',dev)[0]
    cfg=StructuredDecodeConfig(**json.loads((bundle/'decoder.json').read_text()))
    prior=np.load(bundle/'transition_prior.npy');kp=np.load(bundle/'key_prior.npy')
    capacity=load_checkpoint_model(args.capacity_checkpoint,dev)[0] if args.capacity_checkpoint else None
    def nparams(models):return sum(p.numel() for m in models for p in m.parameters())
    params=dict(adaptive=nparams(adaptive),equiharm_cli_5=nparams(old+[ar]),structured=nparams([model]))
    if capacity:params['capacity']=nparams([capacity])
    rows=[]
    for path in args.midis:
        legacy,notes,quarters,meters=midi_to_melody_grid(path)
        native,clock=midi_grid_to_notated(notes,quarters,meters)
        old_batch=build_inference_batch(legacy,2,dev);new_batch=build_inference_batch(native,2,dev)
        model_batch=build_inference_batch(encode_melody_to_grid(notes,quarters,meters,frames_per_beat=8),2,dev) if model.data_time_unit=='quarter_beat_8' else new_batch
        an,am,frames,_,_=read_melody(mido.MidiFile(path))
        scale=2 if paired(an,am.meters,frames) else 1
        if scale==2:an=scale_notes(an,.5);frames=(frames+1)//2
        x,_=features(an,am.meters,frames)
        tensor=torch.from_numpy(x.astype(np.float16).astype(np.float32)).unsqueeze(0)
        def adaptive_call():
            evidence=ensemble([predict(n,tensor) for n in adaptive],WEIGHTS_MIX)
            return decode([v[0].numpy() for v in evidence],frames,
                x[:,:48].reshape(-1,12)[:frames],closure=.35 if scale==2 else 0.)
        def old_call():
            lp,_=get_ar_marginal_logprobs_batch([ar],[1.],old_batch,onset_bias=.35)
            return decode_masked_ensemble_batch(old,[1.3,1.3,1.3,1.1],old_batch,
                num_steps=16,conf_mode='root_prob',refine_rounds=2,use_viterbi=False,
                deglitch=True,prior_chord_logp=lp,prior_weight=.15)
        calls=dict(adaptive=adaptive_call,equiharm_cli_5=old_call,
            structured=lambda:decode_structured_batch(model,model_batch,cfg,prior,key_prior=kp))
        if capacity:
            calls['capacity']=lambda:decode_masked_ensemble_batch([capacity],[1.],new_batch,
                num_steps=16,conf_mode='root_prob',refine_rounds=2,use_viterbi=False,deglitch=True)
        if args.models:
            missing=set(args.models)-set(calls)
            if missing:raise ValueError(f'Requested unavailable generators: {sorted(missing)}')
            calls={name:call for name,call in calls.items() if name in args.models}
        for name,call in calls.items():
            with torch.inference_mode():
                call()  # Untimed warmup, including lazy caches.
                times=[]
                for _ in range(args.repeats):
                    start=time.perf_counter();call();times.append(time.perf_counter()-start)
            row=dict(midi=path,model=name,n_params=params[name],quarters=quarters,
                native_frames=native['T'],legacy_frames=legacy['T'],seconds=times,
                median_seconds=float(np.median(times)),p90_seconds=float(np.quantile(times,.9)))
            rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    save_json(out,dict(device='CPU',platform=platform.platform(),processor=platform.processor(),
        measured_at_utc=datetime.now(timezone.utc).isoformat(),
        torch=torch.__version__,threads=args.threads,batch_size=1,repeats=args.repeats,
        protocol='Resident weights, one warmup. Generation including sequence decoding and bass; '
                 'excluding weights, MIDI IO, feature construction and audio/MIDI rendering. '
                 'Same input files; each model retains its deployment clock.',rows=rows))


if __name__=='__main__':main()
