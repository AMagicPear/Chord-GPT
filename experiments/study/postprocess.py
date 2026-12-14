"""Wait for completed training runs, then finish their VALID-only evaluations."""
import argparse
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--kind',choices=['capacity','structured'],required=True)
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--pooled-key',action='store_true',help='Test whole-melody key evidence after base calibration')
    p.add_argument('runs',nargs='+')
    args=p.parse_args()
    pending=list(args.runs)
    def run(module,*options):
        cmd=[sys.executable,'-u','-m','experiments.study.'+module,*map(str,options)]
        print(' '.join(cmd),flush=True)
        subprocess.run(cmd,check=True)
    while pending:
        ready=[name for name in pending if (Path('runs/study')/name/'valid_full_metrics.json').exists()
               and (not args.pooled_key or (Path('runs/study')/name/'calibration/decoder.json').exists())]
        if not ready:
            time.sleep(15)
            continue
        for name in ready:
            root=Path('runs/study')/name
            if args.kind=='capacity':
                if not (root/'deployment_selection.json').exists():
                    run('capacity_eval','--run-dir',root,'--batch-size',args.batch_size)
            else:
                calibration=root/('calibration_pooled' if args.pooled_key else 'calibration')
                if not (calibration/'decoder.json').exists():
                    run('tune','--checkpoint',root/'best.pt','--out-dir',calibration,
                        '--n-valid',1957,'--jobs',args.jobs,'--batch-size',8,
                        *(['--base-config',root/'calibration/decoder.json'] if args.pooled_key else []))
                for label,options in [('calibrated',[]),('local',['--local'])]:
                    out=root/(('pooled_' if args.pooled_key else '')+label+'_valid.json')
                    if not out.exists():
                        run('evaluate','--checkpoint',root/'best.pt','--split','valid',
                            '--config',calibration/'decoder.json','--batch-size',8,
                            '--out',out,*options)
                stress=root/('stress_pooled_valid' if args.pooled_key else 'stress_valid')
                if not (stress/'rebarred_6_8_common_clock.json').exists():
                    run('stress','--checkpoint',root/'best.pt','--split','valid',
                        '--config',calibration/'decoder.json','--out-dir',stress)
            print('POSTPROCESS DONE',name,flush=True)
            pending.remove(name)


if __name__=='__main__':main()
