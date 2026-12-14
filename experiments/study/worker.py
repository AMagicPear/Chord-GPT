"""Durable one-GPU sequential worker; fails visibly instead of skipping jobs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(); p.add_argument('--gpu',required=True); p.add_argument('jobs',nargs='+')
    args=p.parse_args(); root=Path('logs'); root.mkdir(exist_ok=True)
    lock=(root/f'gpu{args.gpu}.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpu,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    state=dict(gpu=args.gpu,jobs=args.jobs,completed=[])
    def save():
        (root/f'gpu{args.gpu}.status.json').write_text(json.dumps(state,indent=2))
    for spec in args.jobs:
        arch,width,seed=spec.split(':'); name=f'{arch}_d{width}_s{seed}'
        state.update(current=name,started=time.time(),status='running'); save()
        cmd=[sys.executable,'-u','-m','experiments.study.train','--arch',arch,'--width',width,
             '--seed',seed,'--resume']
        with (root/f'{name}.log').open('a') as out:
            code=subprocess.call(cmd,stdout=out,stderr=subprocess.STDOUT,env=env)
        if code:
            state.update(status='failed',returncode=code); save(); return code
        state['completed'].append(name); save()
    state.update(status='complete',current=None); save(); return 0


if __name__=='__main__': sys.exit(main())
