"""Harmonize a MIDI melody using a frozen structured model and decoder bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from harmonizer.data import midi_to_melody_grid,encode_melody_to_grid,FRAMES_PER_BEAT
from harmonizer.harmonize_cli import build_inference_batch,load_checkpoint_model
from harmonizer.structured_decode import StructuredDecodeConfig,decode_structured_batch
from harmonizer.voicing import grid_to_chord_events,write_harmonized_midi
from harmonizer.vocab import chord_to_symbol
from harmonizer.timebase import midi_grid_to_notated,clip_events_to_source


def harmonize(midi_path,model_dir,output=None,device='cpu',track=None,local=False):
    if output is not None and Path(output).resolve()==Path(midi_path).resolve():
        raise ValueError('Choose an output path distinct from the source')
    model_dir=Path(model_dir)
    torch.set_num_threads(4)
    device=torch.device(device)
    model,arch,cfg=load_checkpoint_model(model_dir/'model.pt',device)
    if arch not in ('equiharm_structured','equiharm_packed','equiharm_quarter'): raise ValueError(f'Expected structured model, got {arch}')
    decoder=StructuredDecodeConfig(**json.loads((model_dir/'decoder.json').read_text()))
    prior=np.load(model_dir/'transition_prior.npy')
    key_prior=np.load(model_dir/'key_prior.npy') if (model_dir/'key_prior.npy').exists() else None
    grid,notes,num_beats,meters=midi_to_melody_grid(midi_path,track_index=track)
    quarter=model.data_time_unit=='quarter_beat_8'
    if quarter:
        grid=encode_melody_to_grid(notes,num_beats,meters,frames_per_beat=8);clock=None
    else:
        grid,clock=midi_grid_to_notated(notes,num_beats,meters)
    batch=build_inference_batch(grid,cfg['chord_stride'],device)
    start=time.monotonic()
    pc,pb,po,_=decode_structured_batch(model,batch,decoder,prior,local,key_prior)
    seconds=time.monotonic()-start
    cid,bass,onset=[x[0].cpu().numpy() for x in (pc,pb,po)]
    events=grid_to_chord_events(cid,bass,onset,stride=cfg['chord_stride'],frames_per_beat=8 if quarter else FRAMES_PER_BEAT)
    if clock is not None:
        for event in events:
            event.onset_beat=clock.notated_to_quarter(event.onset_beat)
            event.offset_beat=clock.notated_to_quarter(event.offset_beat)
    events,source_end=clip_events_to_source(events,midi_path)
    midi_path=Path(midi_path)
    output=Path(output) if output else midi_path.with_name(midi_path.stem+'_structured.mid')
    write_harmonized_midi(output,events,source_midi_path=midi_path,melody_notes=notes)
    regions=[]
    for event in events:
        label=chord_to_symbol(event.chord_id,event.bass_pc)
        if regions and regions[-1]['chord']==label and abs(regions[-1]['offset_quarter']-event.onset_beat)<1e-8:
            regions[-1]['offset_quarter']=event.offset_beat
        else:
            regions.append(dict(onset_quarter=event.onset_beat,offset_quarter=event.offset_beat,chord=label))
    manifest=json.loads((model_dir/'manifest.json').read_text()) if (model_dir/'manifest.json').exists() else {}
    return dict(midi_in=str(midi_path),midi_out=str(output),inference_seconds=seconds,
                model_dir=str(model_dir),arch=arch,n_params=sum(p.numel() for p in model.parameters()),
                ensemble_members=getattr(model,'ensemble_members',1),
                model_sha256=manifest.get('model_sha256'),source_run=manifest.get('source_run'),decoder=decoder.to_dict(),
                meter=f"{meters[0]['beats_per_bar']}/{meters[0]['beat_unit']}",
                num_quarter_beats=source_end,
                chord_regions=regions,
                events=[dict(onset_quarter=e.onset_beat,offset_quarter=e.offset_beat,
                             chord=chord_to_symbol(e.chord_id,e.bass_pc)) for e in events])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('midi'); p.add_argument('--model-dir',default='checkpoints/equiharm-structured')
    p.add_argument('--output'); p.add_argument('--device',default='cpu'); p.add_argument('--track',type=int)
    p.add_argument('--local',action='store_true',help='Disable global decoding (ablation)')
    args=p.parse_args()
    result=harmonize(args.midi,args.model_dir,args.output,args.device,args.track,args.local)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
