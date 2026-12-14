"""Start a follow-up queue only after a specific successful worker queue."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',required=True)
    p.add_argument('--after',nargs='+',required=True);p.add_argument('--jobs',nargs='+',required=True)
    args=p.parse_args();status=Path('logs')/f'gpu{args.gpu}.status.json'
    while True:
        state=json.loads(status.read_text())
        if state['status']=='failed':raise RuntimeError(f'Preceding GPU {args.gpu} queue failed: {state}')
        if state['status']=='complete' and set(args.after)<=set(state['completed']):break
        time.sleep(15)
    return subprocess.call([sys.executable,'-u','-m','experiments.study.worker',
                            '--gpu',args.gpu,*args.jobs])


if __name__=='__main__':sys.exit(main())
