"""Build a self-contained listening index with source-aligned chord timelines."""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote

import mido

from harmonizer.data import midi_to_melody_grid


LABELS={'structured':'融合模型','capacity':'容量实验模型',
        'Adaptive_archive':'Adaptive','EquiHarm_CLI_5':'原 EquiHarm'}


def source_clock(path):
    midi=mido.MidiFile(path)
    _,_,_,meters=midi_to_melody_grid(path)
    quarters=max(sum(m.time for m in track) for track in midi.tracks)/midi.ticks_per_beat
    q=seconds=0.;tempo=500000;events=[dict(q=0.,seconds=0.,tempo=tempo)]
    for message in mido.merge_tracks(midi.tracks):
        step=message.time/midi.ticks_per_beat
        q+=step;seconds+=step*tempo/1e6
        if message.type=='set_tempo':
            tempo=message.tempo
            event=dict(q=q,seconds=seconds,tempo=tempo)
            if events[-1]['q']==q:events[-1]=event
            else:events.append(event)
    bars=[];number=1
    for i,meter in enumerate(meters):
        start=float(meter.get('beat',0));end=float(meters[i+1]['beat']) if i+1<len(meters) else quarters
        step=meter['beats_per_bar']*4/meter['beat_unit']
        position=start
        while position<end-1e-8:
            bars.append(dict(q=position,number=number));number+=1;position+=step
    return dict(quarters=quarters,seconds=seconds,tempo=events,meters=meters,bars=bars)


def normalize_events(row):
    result=[]
    for event in row['events']:
        if isinstance(event,dict):a,b,label=event['onset_quarter'],event['offset_quarter'],event['chord']
        else:a,b,label=event
        result.append(dict(a=float(a),b=float(b),chord=label))
    regions=[]
    for event in result:
        if regions and regions[-1]['chord']==event['chord'] and abs(regions[-1]['b']-event['a'])<1e-6:
            regions[-1]['b']=event['b']
        else:regions.append(dict(event))
    return result,regions


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',default='outputs/harmony-study/examples.json')
    p.add_argument('--out',default='outputs/harmony-study/listen.html')
    p.add_argument('--audio-dir');p.add_argument('--final',action='store_true')
    p.add_argument('--require-audio',action='store_true')
    args=p.parse_args();out=Path(args.out);audio=Path(args.audio_dir) if args.audio_dir else out.parent/'audio'
    rows=json.loads(Path(args.manifest).read_text());songs={}
    for row in rows:
        source=Path(row['midi_in']);name=str(source)
        if name not in songs:songs[name]=dict(name=source.stem,**source_clock(source),models=[])
        events,regions=normalize_events(row)
        mp3=audio/(Path(row['midi_out']).stem+'.mp3')
        if args.require_audio and not mp3.exists():raise FileNotFoundError(mp3)
        songs[name]['models'].append(dict(id=row['model'],name=LABELS[row['model']],
            audio=quote(os.path.relpath(mp3,out.parent)),events=events,regions=regions,
            available=mp3.exists(),source_run=row.get('source_run'),n_params=row.get('n_params')))
    order={name:i for i,name in enumerate(LABELS)}
    for song in songs.values():song['models'].sort(key=lambda row:order[row['id']])
    payload=dict(stage='final' if args.final else 'development',songs=list(songs.values()))
    template=Path(__file__).with_name('listen.html').read_text()
    html=template.replace('__LISTENING_DATA__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c'))
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(html)
    print(f'{out}: {len(songs)} songs, {len(rows)} listening variants',flush=True)


if __name__=='__main__':main()
