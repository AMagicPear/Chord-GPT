"""Summarize run histories and capacity curves without accessing TEST labels."""
import argparse
import csv
import json
from pathlib import Path


def score(m):
    boundary=m['change_f1_tol2'] if 'change_f1_tol2' in m else m['hr_f1_tol2']
    return .4*m['chroma_f1']+.3*m['majmin_acc']+.2*m['exact_acc']+.1*boundary


def scan(root):
    records=[]
    for path in sorted(Path(root).glob('*/meta.json')):
        meta=json.loads(path.read_text()); history_path=path.parent/'history.json'
        hist=json.loads(history_path.read_text()) if history_path.exists() else []
        if not hist: continue
        observed=[r for r in hist if 'selection_score' in r]
        best=max(observed,key=lambda r:r['selection_score']) if observed else {}
        full=path.parent/'valid_full_metrics.json'
        m=json.loads(full.read_text()) if full.exists() else {}
        deployment=path.parent/('deployment_valid.json' if meta['args']['arch']=='masked' else 'calibrated_valid.json')
        deployed=json.loads(deployment.read_text()) if deployment.exists() else {}
        variant='base'
        pooled=path.parent/'pooled_calibrated_valid.json'
        if meta['args']['arch']!='masked' and pooled.exists():
            candidate=json.loads(pooled.read_text())
            if not deployed or score(candidate['metrics'])>score(deployed['metrics']):
                deployed=candidate;variant='pooled_key'
        dm=deployed.get('metrics',{})
        records.append(dict(run=path.parent.name,arch=meta['args']['arch'],width=meta['args']['width'],
             seed=meta['args']['seed'],params=meta['n_params'],epochs=len(hist),
             best_epoch=best.get('epoch'),subset_score=best.get('selection_score'),
             full_valid_score=score(m) if m else None,root_acc=m.get('root_acc'),
             exact_acc=m.get('exact_acc'),chroma_f1=m.get('chroma_f1'),hr_f1_tol2=m.get('hr_f1_tol2'),
             deployment_epoch=deployed.get('epoch',best.get('epoch')) if deployed else None,
             deployment_decoder='advanced16' if meta['args']['arch']=='masked' else 'calibrated_global',
             deployment_variant=variant,
             deployment_score=score(dm) if dm else None,
             deployment_root_acc=dm.get('root_acc'),deployment_exact_acc=dm.get('exact_acc'),
             deployment_chroma_f1=dm.get('chroma_f1'),deployment_change_f1_tol2=dm.get('change_f1_tol2'),
             train_full=hist[-1]['train_full_mask']['total'],valid_full=hist[-1]['valid_full_mask']['total'],
             gap=hist[-1]['valid_full_mask']['total']-hist[-1]['train_full_mask']['total'],
             train_seconds=sum(r['train_seconds'] for r in hist),complete=full.exists()))
    return records


def main():
    p=argparse.ArgumentParser(); p.add_argument('--runs',default='runs/study')
    p.add_argument('--out-dir',default='experiments/results/capacity-study'); p.add_argument('--plot',action='store_true')
    args=p.parse_args(); records=scan(args.runs); out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    (out/'capacity.json').write_text(json.dumps(records,indent=2))
    if records:
        with (out/'capacity.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    print(json.dumps(records,indent=2),flush=True)
    if not args.plot or not records: return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
    for arch,color in [('masked','#3677a8'),('structured','#c06727'),('structured_rhythm','#388254')]:
        rr=[r for r in records if r['arch']==arch and r['complete']]
        for metric,ax,label in [('root_acc',axes[0],'Root accuracy'),('exact_acc',axes[1],'Exact chord accuracy'),
                                ('chroma_f1',axes[2],'Chroma F1')]:
            # Shared deployment decoder for the capacity family; the structured
            # family is calibrated and reported separately in the final report.
            rr=[dict(r,**{metric:r['deployment_'+metric]}) for r in rr
                if r.get('deployment_'+metric) is not None]
            for r in rr: ax.scatter(r['params']/1e6,r[metric]*100,color=color,alpha=.7)
            widths=sorted(set(r['width'] for r in rr))
            if widths:
                xs=[]; ys=[]; errors=[]
                for d in widths:
                    group=[r for r in rr if r['width']==d]
                    values=[r[metric]*100 for r in group]; mean=sum(values)/len(values)
                    xs.append(group[0]['params']/1e6); ys.append(mean)
                    errors.append((sum((v-mean)**2 for v in values)/(len(values)-1))**.5
                                  if len(values)>1 else float('nan'))
                ax.errorbar(xs,ys,yerr=errors,label=arch,color=color,capsize=3)
            ax.set_xscale('log'); ax.set_xlabel('Parameters (millions, log scale)'); ax.set_ylabel(label+' (%)')
            ax.grid(alpha=.2)
    fig.suptitle('Deployment decoding; error bars = training-seed SD (when n > 1)')
    axes[0].legend(); fig.savefig(out/'capacity.svg'); fig.savefig(out/'capacity.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
    for r in records:
        if r['arch']!='masked' or r['seed']!=42: continue
        history=json.loads((Path(args.runs)/r['run']/'history.json').read_text())
        line=ax.plot([h['epoch'] for h in history],[h['valid_full_mask']['total'] for h in history],label=f"{r['params']/1e6:.2f}M VALID")[0]
        ax.plot([h['epoch'] for h in history],[h['train_full_mask']['total'] for h in history],
                color=line.get_color(),linestyle='--',alpha=.6)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Fully masked EMA loss'); ax.legend(ncol=2); ax.grid(alpha=.2)
    fig.savefig(out/'learning-curves.svg'); fig.savefig(out/'learning-curves.png',dpi=180)


if __name__=='__main__': main()
