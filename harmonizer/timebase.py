"""Explicit conversion between MIDI quarter notes and Hooktheory notated beats."""
from __future__ import annotations

from bisect import bisect_right

from .data import encode_melody_to_grid,_build_metric_features


class MeterClock:
    """Piecewise linear, invertible clock; phase resets at meter changes."""
    def __init__(self,meters,source='quarter'):
        if source not in ('quarter','notated'): raise ValueError(source)
        events=sorted(meters or [],key=lambda m:m.get('beat',0))
        if not events or events[0].get('beat',0)>0:
            events=[dict(beat=0,beats_per_bar=4,beat_unit=4)]+events
        self.quarters=[]; self.notated=[]; self.meters=[]
        for event in events:
            t=float(event.get('beat',0))
            if not self.meters: q=n=t
            elif source=='quarter':
                q=t; n=self.quarter_to_notated(q)
            else:
                n=t; q=self.notated_to_quarter(n)
            self.quarters.append(q); self.notated.append(n); self.meters.append(dict(event))

    def quarter_to_notated(self,q):
        k=max(0,bisect_right(self.quarters,q)-1)
        den=self.meters[k]['beat_unit']
        return self.notated[k]+(q-self.quarters[k])*den/4.

    def notated_to_quarter(self,n):
        k=max(0,bisect_right(self.notated,n)-1)
        den=self.meters[k]['beat_unit']
        return self.quarters[k]+(n-self.notated[k])*4./den

    def notated_meters(self):
        return [dict(m,beat=n) for m,n in zip(self.meters,self.notated)]


def midi_grid_to_notated(notes,num_quarters,meters):
    """Build the training-compatible grid without modifying source MIDI ticks."""
    clock=MeterClock(meters)
    native=[dict(note,onset=clock.quarter_to_notated(note['onset']),
                 offset=clock.quarter_to_notated(note['offset'])) for note in notes]
    n=clock.quarter_to_notated(num_quarters)
    native_meters=clock.notated_meters()
    grid=encode_melody_to_grid(native,n,native_meters)
    metric,ids=_build_metric_features(grid['T'],native_meters,notated_beats=True)
    grid['scalar_feats'][:,6:26]=metric
    grid['meter_ids']=ids
    grid['time_unit']='notated_beat'
    return grid,clock


def clip_events_to_source(events,midi_path):
    """Clip padded analysis bars to the original MIDI's exact final tick."""
    import mido
    from .voicing import ChordEvent
    midi=mido.MidiFile(str(midi_path))
    end=max((sum(msg.time for msg in track) for track in midi.tracks),default=0)/midi.ticks_per_beat
    clipped=[ChordEvent(e.onset_beat,min(e.offset_beat,end),e.chord_id,e.bass_pc)
             for e in events if e.onset_beat<end and e.offset_beat>e.onset_beat]
    return clipped,end
