"""Uniform quarter-note clock, retaining eighth-note-denominator precision."""
import gzip
import json
import os
from pathlib import Path
import pickle

import numpy as np

from harmonizer.data import encode_hooktheory_song,load_or_build_split,HarmonizationDataset
from harmonizer.timebase import MeterClock

TIME_UNIT='quarter_beat_8'


def compound_payload(payload,rebar=False):
    ann=payload['annotations'];changed=dict(ann)
    factor=2 if rebar else 1
    changed['num_beats']=float(ann.get('num_beats') or 0)*factor
    for key in ['melody','harmony']:
        changed[key]=[dict(e,onset=float(e['onset'])*factor,offset=float(e['offset'])*factor)
                      for e in ann.get(key,[])]
    changed['meters']=[dict(m,beat=float(m['beat'])*factor,beat_unit=8) for m in ann['meters']]
    changed['keys']=[dict(e,beat=float(e.get('beat',0))*factor) for e in ann.get('keys',[])]
    return dict(payload,annotations=changed)


def encode_quarter_song(song_id,payload):
    ann=payload['annotations'];clock=MeterClock(ann.get('meters'),source='notated')
    changed=dict(ann,num_beats=clock.notated_to_quarter(float(ann.get('num_beats') or 0)))
    for key in ['melody','harmony']:
        changed[key]=[dict(e,onset=clock.notated_to_quarter(float(e['onset'])),
            offset=clock.notated_to_quarter(float(e['offset']))) for e in ann.get(key,[])]
    changed['meters']=[dict(m,beat=q) for m,q in zip(clock.meters,clock.quarters)]
    changed['keys']=[dict(e,beat=clock.notated_to_quarter(float(e.get('beat',0)))) for e in ann.get('keys',[])]
    song=encode_hooktheory_song(song_id,dict(payload,annotations=changed),frames_per_beat=8)
    if song is not None:song['time_unit']=TIME_UNIT
    return song


def load_quarter_split(split,data_path='data/Hooktheory.json.gz',cache_dir='cache/study'):
    cache=Path(cache_dir)/('quarter8_'+split.lower()+'.pkl')
    if cache.exists():
        with cache.open('rb') as f:return pickle.load(f)
    with gzip.open(data_path,'rt') as f:raw=json.load(f)
    ids={s['song_id'] for s in load_or_build_split(split,data_path=data_path,cache_dir=cache_dir)}
    songs=[]
    for sid,row in sorted(raw.items()):
        ann=row['annotations']
        if sid in ids:
            song=encode_quarter_song(sid,row)
            assert song is not None and song['T']>=4, f'Clock conversion dropped {sid}'
            songs.append(song)
    assert len(songs)==len(ids)
    cache.parent.mkdir(parents=True,exist_ok=True)
    temp=cache.with_suffix(f'.{os.getpid()}.tmp')
    with temp.open('wb') as f:pickle.dump(songs,f,pickle.HIGHEST_PROTOCOL)
    temp.replace(cache)
    return songs


class QuarterPulseDataset(HarmonizationDataset):
    """Same TRAIN notation mixture as packed_pulse, on a physical quarter grid."""
    def __init__(self,songs,data_path='data/Hooktheory.json.gz',**kwargs):
        super().__init__(songs,**kwargs)
        with gzip.open(data_path,'rt') as f:raw=json.load(f)
        rebarred=[];same_bar=[];self.eligible=[]
        for song in songs:
            payload=raw[song['song_id']];meters=payload['annotations'].get('meters') or []
            ok=len(meters)==1 and float(meters[0].get('beat',0))==0 and (
                meters[0]['beats_per_bar'],meters[0]['beat_unit'])==(6,4)
            self.eligible.append(ok)
            rebarred.append(encode_quarter_song(song['song_id'],compound_payload(payload,rebar=True)) if ok else song)
            same_bar.append(encode_quarter_song(song['song_id'],compound_payload(payload)) if ok else song)
        self.rebarred=HarmonizationDataset(rebarred,**kwargs)
        self.same_bar=HarmonizationDataset(same_bar,**kwargs)

    def __getitem__(self,idx):
        if self.eligible[idx]:
            draw=np.random.random()
            if draw<.25:return self.rebarred[idx]
            if draw<.5:return self.same_bar[idx]
        return super().__getitem__(idx)


def native_path_indices(song,n_outputs):
    clock=MeterClock(song['meters'],source='notated')
    quarters=np.array([clock.notated_to_quarter(f/4) for f in range(song['T'])])
    return np.clip(np.floor(quarters*4+1e-8).astype(np.int64),0,n_outputs-1)


def project_predictions(native_songs,predictions):
    result=[]
    for song,pred in zip(native_songs,predictions):
        index=native_path_indices(song,len(pred['chord_id']))
        row={k:np.asarray(pred[k])[index] for k in ['chord_id','chord_bass']}
        onset=np.zeros(song['T'],np.int8);clock=MeterClock(song['meters'],source='notated')
        for pos in np.flatnonzero(pred['chord_onset']):
            target=int(round(clock.quarter_to_notated(pos/4)*4))
            if 0<=target<len(onset):onset[target]=1
        row['chord_onset']=onset;result.append(row)
    return result
