"""Correct notated-beat metric features, leaving the legacy baseline untouched."""
import gzip
import json
import numpy as np

from harmonizer.data import load_or_build_split,_build_metric_features,HarmonizationDataset,encode_hooktheory_song


def load_study_split(split,**kwargs):
    songs=load_or_build_split(split,**kwargs)
    result=[]
    for source in songs:
        song=dict(source)
        metric,ids=_build_metric_features(song['T'],song['meters'],notated_beats=True)
        features=song['scalar_feats'].copy()
        features[:,6:26]=metric
        song.update(scalar_feats=features,meter_ids=ids,time_unit='notated_beat')
        result.append(song)
    return result


def transfer_compound_meter(source):
    """Re-notate 6/4, 9/4, 12/4 as eighth-note compound meters.

    Keep notated note/chord times and bar positions. This is a symbolic tempo
    equivalence, not a time stretch of the labels relative to the melody.
    """
    meters=[]; changed=False
    for m in source['meters']:
        m=dict(m)
        if m['beat_unit']==4 and m['beats_per_bar'] in (6,9,12):
            m['beat_unit']=8; changed=True
        meters.append(m)
    if not changed:return source
    song=dict(source,meters=meters)
    metric,ids=_build_metric_features(song['T'],meters,notated_beats=True)
    features=song['scalar_feats'].copy();features[:,6:26]=metric
    song.update(scalar_feats=features,meter_ids=ids)
    return song


class MeterTransferDataset(HarmonizationDataset):
    def __init__(self,songs,**kwargs):
        super().__init__(songs,**kwargs)
        variants=[transfer_compound_meter(s) for s in songs]
        self.eligible=[a is not b for a,b in zip(songs,variants)]
        self.transferred=HarmonizationDataset(variants,**kwargs)

    def __getitem__(self,idx):
        if self.eligible[idx] and np.random.random()<.5:
            return self.transferred[idx]
        return super().__getitem__(idx)


def rebar_compound_notation(song_id,payload):
    """One 6/4 bar -> two 6/8 bars, preserving every physical note/event time.

    Only single-meter 6/4 excerpts are eligible. Doubling notated timestamps
    when the denominator doubles preserves quarter-note time exactly. Re-encode
    from the original events so onset, duration and within-note phase features
    stay consistent, including notes finer than the original grid.
    """
    ann=payload['annotations'];meters=ann.get('meters') or []
    if len(meters)!=1 or float(meters[0].get('beat',0))!=0 or (meters[0]['beats_per_bar'],meters[0]['beat_unit'])!=(6,4):
        return None
    changed=dict(ann,num_beats=float(ann.get('num_beats') or 0)*2)
    for name in ['melody','harmony']:
        changed[name]=[dict(event,onset=float(event['onset'])*2,offset=float(event['offset'])*2)
                       for event in ann.get(name,[])]
    changed['meters']=[dict(meters[0],beat=float(meters[0]['beat'])*2,beat_unit=8)]
    changed['keys']=[dict(event,beat=float(event.get('beat',0))*2) for event in ann.get('keys',[])]
    song=encode_hooktheory_song(song_id,dict(payload,annotations=changed))
    metric,ids=_build_metric_features(song['T'],song['meters'],notated_beats=True)
    feats=song['scalar_feats'].copy();feats[:,6:26]=metric
    song.update(scalar_feats=feats,meter_ids=ids,time_unit='notated_beat')
    return song


class PulseTransferDataset(HarmonizationDataset):
    """TRAIN-only mixture of original, same-bar, and two-bar compound notation."""
    def __init__(self,songs,data_path='data/Hooktheory.json.gz',**kwargs):
        super().__init__(songs,**kwargs)
        with gzip.open(data_path,'rt') as f:raw=json.load(f)
        variants=[rebar_compound_notation(s['song_id'],raw[s['song_id']]) for s in songs]
        self.eligible=[v is not None for v in variants]
        self.rebarred=HarmonizationDataset([v if v is not None else s for s,v in zip(songs,variants)],**kwargs)
        self.same_bar=HarmonizationDataset([transfer_compound_meter(s) if ok else s
            for s,ok in zip(songs,self.eligible)],**kwargs)

    def __getitem__(self,idx):
        if self.eligible[idx]:
            draw=np.random.random()
            if draw<.25:return self.rebarred[idx]
            if draw<.5:return self.same_bar[idx]
        return super().__getitem__(idx)
