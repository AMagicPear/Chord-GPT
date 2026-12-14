"""Check rendered listening files against source clocks and record fingerprints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess

from .listen import source_clock
from .train import save_json


def check(row,audio_dir):
    midi=Path(row['midi_out']);audio=audio_dir/(midi.stem+'.mp3')
    clock=source_clock(row['midi_in'])
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
        'format=duration:stream=sample_rate,channels','-of','json',str(audio)],text=True))
    duration=float(probe['format']['duration']);stream=probe['streams'][0]
    assert int(stream['sample_rate'])==44100 and stream['channels']==2,str(audio)
    assert clock['seconds']-.1<=duration<=clock['seconds']+5,(audio,duration,clock['seconds'])
    volume=subprocess.run(['ffmpeg','-hide_banner','-i',str(audio),'-af','volumedetect',
        '-f','null','-'],capture_output=True,text=True,check=True).stderr
    peak=float(re.search(r'max_volume: ([\-\d.]+) dB',volume).group(1))
    assert -60<peak<0,(audio,peak)
    rendered=mido_duration(midi)
    assert abs(rendered-clock['quarters'])<1e-8,(midi,rendered,clock['quarters'])
    return dict(model=row['model'],source=row['midi_in'],midi=str(midi),audio=str(audio),
        source_seconds=clock['seconds'],audio_seconds=duration,peak_dbfs=peak,
        midi_sha256=hashlib.sha256(midi.read_bytes()).hexdigest(),
        audio_sha256=hashlib.sha256(audio.read_bytes()).hexdigest())


def mido_duration(path):
    import mido
    midi=mido.MidiFile(path)
    return max(sum(m.time for m in track) for track in midi.tracks)/midi.ticks_per_beat


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',default='outputs/harmony-study/examples.json')
    p.add_argument('--audio-dir',default='outputs/harmony-study/audio')
    p.add_argument('--out',default='experiments/results/capacity-study/listening-audio-check.json')
    args=p.parse_args();rows=json.loads(Path(args.manifest).read_text())
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(lambda row:check(row,Path(args.audio_dir)),rows))
    save_json(Path(args.out),dict(n_files=len(results),checks='44.1 kHz stereo, source duration plus '
        'at most 5 seconds of release/reverb, non-silent unclipped audio, exact source MIDI end tick',files=results))
    print(f'Checked {len(results)} audio and MIDI pairs',flush=True)


if __name__=='__main__':main()
