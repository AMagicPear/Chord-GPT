"""Produce MIDI listening comparisons using the same voicing and velocities."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import sys

import mido
import numpy as np

from harmonizer.data import midi_to_melody_grid
from harmonizer.harmonize_cli import harmonize_midi_file
from harmonizer.voicing import ChordEvent,write_harmonized_midi
from harmonizer.vocab import CANONICAL_QUALITIES,chord_to_symbol
from scripts.harmonize_structured import harmonize
from .train import save_json


def adaptive_common_renderer(source,dest,baseline_dir):
    sys.path.insert(0,str(Path(baseline_dir).resolve()))
    from arranger.midi import read_melody
    from arranger.decode import harmonize as adaptive_harmonize
    from arranger.pulse import paired
    from arranger.data import SHAPES
    midi=mido.MidiFile(source)
    notes,meter,frames,track,end=read_melody(midi)
    grouped=paired(notes,meter.meters,frames)
    segments=adaptive_harmonize(notes,meter.meters,frames,rhythm='adaptive')
    qualities={tuple(q.pcs):q.id for q in CANONICAL_QUALITIES}
    mapping=[qualities.get(tuple(sorted(set(np.cumsum(gaps)%12)-{0})),-1)
             for gaps in SHAPES.values()]
    events=[]
    for a,b,root,q in segments:
        assert mapping[q]>=0
        begin=a
        # Match the archive's reattacks, while sharing the renderer itself.
        for i in range(a+1,b+1):
            k=bisect_right(meter.beats,i/4)-1
            period=meter.meters[k]['beats_per_bar']*4*(2 if grouped else 1)
            if i==b or (i-round(meter.beats[k]*4))%period==0:
                start=meter.to_tick(begin);stop=min(end,meter.to_tick(i))
                if stop>start:
                    events.append(ChordEvent(start/midi.ticks_per_beat,stop/midi.ticks_per_beat,
                                              root*26+mapping[q],root))
                begin=i
    _,framework_notes,_,_=midi_to_melody_grid(source)
    write_harmonized_midi(dest,events,source_midi_path=source,melody_notes=framework_notes)
    return dict(midi_in=str(source),midi_out=str(dest),rhythm='adaptive',
        renderer='shared_DP_piano',events=[dict(onset_quarter=e.onset_beat,offset_quarter=e.offset_beat,
            chord=chord_to_symbol(e.chord_id,e.bass_pc)) for e in events])


def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',required=True)
    p.add_argument('--capacity-checkpoint');p.add_argument('--include-baselines',action='store_true')
    p.add_argument('--adaptive-dir',default='cache/study/adaptive_baseline')
    p.add_argument('--out-dir',default='outputs/harmony-study');p.add_argument('midis',nargs='+')
    args=p.parse_args();out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
    manifest=out/'examples.json'
    existing=json.loads(manifest.read_text()) if manifest.exists() else []
    results={(r['model'],r['midi_in']):r for r in existing}
    def record(model,result):
        results[(model,result['midi_in'])]=dict(model=model,**result)
    for source in map(Path,args.midis):
        record('structured',harmonize(source,args.bundle,out/(source.stem+'_structured.mid')))
        if args.capacity_checkpoint:
            result=harmonize_midi_file(source,masked_checkpoints=[args.capacity_checkpoint],
                ar_prior_weight=0.,num_steps=16,conf_mode='root_prob',refine_rounds=2,
                output_path=out/(source.stem+'_capacity.mid'),device_str='cpu',clip_to_source_end=True)
            record('capacity',result)
        if args.include_baselines:
            from scripts.harmonize_equiharm import DEFAULT_MASKED_CKPTS,DEFAULT_AR_CKPTS,DEFAULT_MASKED_WEIGHTS
            result=harmonize_midi_file(source,masked_checkpoints=DEFAULT_MASKED_CKPTS,
                ar_checkpoints=DEFAULT_AR_CKPTS,masked_weights=DEFAULT_MASKED_WEIGHTS,ar_prior_weight=.15,
                num_steps=16,conf_mode='root_prob',refine_rounds=2,onset_bias=.35,
                output_path=out/(source.stem+'_equiharm.mid'),device_str='cpu',clip_to_source_end=True)
            record('EquiHarm_CLI_5',result)
            record('Adaptive_archive',adaptive_common_renderer(
                source,out/(source.stem+'_adaptive.mid'),args.adaptive_dir))
        save_json(manifest,list(results.values()))
        print(source.name,'rendered',flush=True)


if __name__=='__main__':main()
