"""Render comparison MIDI files with identical piano, gain and audio settings."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    p=argparse.ArgumentParser(); p.add_argument('midis',nargs='+');p.add_argument('--soundfont',required=True)
    p.add_argument('--out-dir',required=True)
    args=p.parse_args(); out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
    if not shutil.which('fluidsynth') or not shutil.which('ffmpeg'):
        raise RuntimeError('Rendering requires fluidsynth and ffmpeg on PATH')
    for source in args.midis:
        source=Path(source)
        with tempfile.TemporaryDirectory(prefix='harmonization-audio-') as tmp:
            wav=Path(tmp)/'piano.wav'
            subprocess.run(['fluidsynth','-ni','-g','0.6','-R','0.15','-C','0',
                            '-F',str(wav),'-r','44100',args.soundfont,str(source)],check=True)
            dest=out/(source.stem+'.mp3')
            subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(wav),
                '-af','alimiter=limit=0.95:level=false','-codec:a','libmp3lame','-q:a','2',str(dest)],check=True)
            print(dest,flush=True)


if __name__=='__main__':main()
