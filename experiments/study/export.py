"""Export compact inference weights with frozen decoder settings and provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import torch


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True)
    p.add_argument('--calibration'); p.add_argument('--metrics'); p.add_argument('--out-dir',required=True)
    args=p.parse_args(); source=Path(args.checkpoint);out=Path(args.out_dir)
    out.mkdir(parents=True,exist_ok=True)
    ck=torch.load(source,map_location='cpu',weights_only=False)
    compact={k:ck[k] for k in ['arch','config','epoch','step','best_score','data_time_unit','model_state_dict',
                              'ensemble_members','ensemble_weights','source_members'] if k in ck}
    # Keep optimizer, raw non-EMA weights, and RNG out of deployment bundles.
    torch.save(compact,out/'model.pt')
    if ck['arch'] in ('equiharm_structured','equiharm_packed','equiharm_quarter'):
        if not args.calibration: raise ValueError('Structured export needs a frozen calibration directory')
        for name in ['decoder.json','transition_prior.npy','key_prior.npy']:
            shutil.copy2(Path(args.calibration)/name,out/name)
    if args.metrics: shutil.copy2(args.metrics,out/'metrics.json')
    meta_path=source.parent/'meta.json'
    if meta_path.exists(): shutil.copy2(meta_path,out/'training.json')
    manifest=dict(source_run=source.parent.name,selected_epoch=ck['epoch'],
        model_sha256=sha256(out/'model.pt'),
        data_time_unit=ck.get('data_time_unit','legacy_quarter'),arch=ck['arch'],
        ensemble_members=ck.get('ensemble_members',1),
        source_checkpoint_sha256=sha256(source),
        n_params=sum(v.numel() for k,v in ck['model_state_dict'].items()
                     if not k.endswith('num_batches_tracked')))
    manifest['files_sha256']={p.name:sha256(p) for p in sorted(out.iterdir())
                              if p.is_file() and p.name!='manifest.json'}
    root=Path(__file__).resolve().parents[2]
    data=root/'data/Hooktheory.json.gz'
    if data.exists():manifest['dataset_sha256']=sha256(data)
    paths=[*sorted((root/'harmonizer').rglob('*.py')),
           *sorted((root/'experiments/study').glob('*.py')),
           root/'scripts/harmonize_structured.py',root/'scripts/harmonize_capacity.py']
    manifest['source_sha256']={str(p.relative_to(root)):sha256(p) for p in paths if p.exists()}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
