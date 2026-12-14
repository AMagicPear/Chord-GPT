"""Controlled capacity experiment; no TEST access during training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from harmonizer.data import HarmonizationDataset, collate_harmonization_batch, load_or_build_split
from harmonizer.decoding import evaluate_model_on_songs
from harmonizer.metrics import evaluate_predictions
from harmonizer.models.equiharm_masked import EquiHarmMasked, EquiHarmMaskedConfig
from harmonizer.train import LengthBucketBatchSampler, ModelEMA, make_optimizer, eval_val_loss
from .data import load_study_split,MeterTransferDataset,PulseTransferDataset
from .quarter import load_quarter_split,project_predictions,TIME_UNIT,QuarterPulseDataset


def subset(songs, n):
    return sorted(songs, key=lambda s: hashlib.sha256(str(s['song_id']).encode()).hexdigest())[:n]


def save_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--width', type=int, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=24)
    p.add_argument('--arch', choices=['masked', 'structured', 'structured_rhythm','packed','packed_rhythm','packed_pulse','quarter','quarter_pulse'], default='masked')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--benchmark', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--gradient-checkpointing', action='store_true',
                   help='Recompute block activations to fit wider models at the same batch size')
    p.add_argument('--out-dir', default='runs/study')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    quarter=args.arch.startswith('quarter');maximum=1024 if quarter else 512
    unit=TIME_UNIT if quarter else 'notated_beat'
    cfg = EquiHarmMaskedConfig(d_fiber=args.width, n_enc_layers=6, n_dec_layers=0 if quarter or args.arch.startswith('packed') else 6,
                              dropout=.15, chord_stride=2)
    if args.arch == 'masked':
        model = EquiHarmMasked(cfg).to(device)
    elif quarter:
        from harmonizer.models.equiharm_packed import EquiHarmQuarter
        model=EquiHarmQuarter(cfg).to(device)
    elif args.arch.startswith('packed'):
        from harmonizer.models.equiharm_packed import EquiHarmPacked
        model=EquiHarmPacked(cfg).to(device)
    else:
        from harmonizer.models.equiharm_structured import EquiHarmStructured
        model = EquiHarmStructured(cfg).to(device)
    name = f'{args.arch}_d{args.width}_s{args.seed}'
    model.gradient_checkpointing=args.gradient_checkpointing
    run = Path(args.out_dir) / name
    run.mkdir(parents=True, exist_ok=True)
    loader_fn=load_quarter_split if quarter else load_study_split
    train = loader_fn('train', data_path='data/Hooktheory.json.gz', cache_dir='cache/study')
    valid = loader_fn('valid', data_path='data/Hooktheory.json.gz', cache_dir='cache/study')
    native_valid=load_study_split('valid',data_path='data/Hooktheory.json.gz',cache_dir='cache/study') if quarter else valid
    dataset_type=QuarterPulseDataset if args.arch=='quarter_pulse' else PulseTransferDataset if args.arch.endswith('_pulse') else MeterTransferDataset if args.arch.endswith('_rhythm') else HarmonizationDataset
    train_ds = dataset_type(train, max_mel_len=maximum, chord_stride=2,
                                    augment_transpose=False, random_crop=True,crop_alignment=8 if quarter else 4)
    lengths=[min(s['T']*(2 if args.arch=='packed_pulse' and train_ds.eligible[i] else 1),maximum)
             for i,s in enumerate(train)]
    sampler = LengthBucketBatchSampler(lengths,args.batch_size,seed=args.seed)
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=2,
                        collate_fn=collate_harmonization_batch, pin_memory=True, persistent_workers=True)
    def loss_loader(songs):
        ds = HarmonizationDataset(sorted(songs,key=lambda s:s['T']), max_mel_len=maximum,
                                  chord_stride=2, augment_transpose=False, random_crop=False)
        return DataLoader(ds,batch_size=args.batch_size,collate_fn=collate_harmonization_batch)
    valid_sub = subset(valid,384)
    native_sub=subset(native_valid,384)
    train_sub = subset(train,384)
    vl, tl = loss_loader(valid_sub), loss_loader(train_sub)
    params = sum(x.numel() for x in model.parameters())
    meta = dict(args=vars(args), config=cfg.to_dict(), n_params=params,data_time_unit=unit,
                train_count=len(train), valid_count=len(valid),
                selection_ids=[s['song_id'] for s in valid_sub],
                train_probe_ids=[s['song_id'] for s in train_sub])
    if (run/'meta.json').exists() and not args.benchmark:
        if not args.resume:
            raise ValueError(f'Run already exists: {run}; choose another output directory or --resume')
        previous=json.loads((run/'meta.json').read_text())
        for key in ['arch','width','seed','epochs','batch_size']:
            if previous['args'][key]!=vars(args)[key]:
                raise ValueError(f'Resume would change {key}; use a separate run instead')
        if previous['config']!=cfg.to_dict():raise ValueError('Resume model configuration changed')
    else:
        save_json(run/'meta.json',meta)
    print(f'{name}: {params:,} parameters; {len(loader)} batches/epoch',flush=True)
    opt = make_optimizer(model,lr=4e-4,weight_decay=.05)
    ema = ModelEMA(model)
    hist=[]; best=-1.; step=0; start_epoch=1
    total=args.epochs*len(loader); warm=max(10,int(total*.05))
    if args.resume and (run/'last.pt').exists():
        ck=torch.load(run/'last.pt',map_location=device)
        model.load_state_dict(ck['raw_state_dict']); ema.ema.load_state_dict(ck['model_state_dict'])
        opt.load_state_dict(ck['optimizer']); step=ck['step']; start_epoch=ck['epoch']+1
        best=ck['best_score']; hist=json.loads((run/'history.json').read_text())
        random.setstate(ck['random']); np.random.set_state(ck['numpy'])
        torch.set_rng_state(ck['torch'].cpu()); torch.cuda.set_rng_state_all([t.cpu() for t in ck['cuda']])
        sampler.epoch=start_epoch-1
    def lr_at(i):
        if i<warm: return 4e-4*(i+1)/warm
        return 2e-5+.5*(4e-4-2e-5)*(1+math.cos(math.pi*min(1,(i-warm)/max(1,total-warm))))
    def checkpoint(ep):
        return dict(arch='equiharm_masked' if args.arch=='masked' else 'equiharm_quarter' if quarter else 'equiharm_packed' if args.arch.startswith('packed') else 'equiharm_structured',
                    config=cfg.to_dict(),epoch=ep,step=step,best_score=best,data_time_unit=unit,
                    model_state_dict=ema.ema.state_dict(),raw_state_dict=model.state_dict())
    for ep in range(start_epoch,args.epochs+1):
        t0=time.monotonic(); model.train(); sums={}; count=0
        for batch in loader:
            batch={k:v.to(device,non_blocking=True) for k,v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                out=model(batch); loss,stats=model.compute_loss(batch,out)
            if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite loss at {ep}/{step}')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            for pg in opt.param_groups: pg['lr']=lr_at(step)
            opt.step(); step+=1; ema.update(model,step); count+=1
            for k,v in stats.items(): sums[k]=sums.get(k,0)+v
            if args.benchmark and count==20:
                torch.cuda.synchronize()
                print(json.dumps(dict(seconds=time.monotonic()-t0,batches=count,
                    peak_gb=torch.cuda.max_memory_allocated()/1e9,params=params)),flush=True)
                return
        row=dict(epoch=ep,step=step,train={k:v/count for k,v in sums.items()},
                 train_seconds=time.monotonic()-t0,lr=lr_at(step))
        row['train_full_mask']=eval_val_loss(ema.ema,tl,device)
        row['valid_full_mask']=eval_val_loss(ema.ema,vl,device)
        if ep==1 or ep%4==0 or ep==args.epochs:
            if args.arch=='masked':
                pred,_=evaluate_model_on_songs(ema.ema,valid_sub,model_type='masked',
                          chord_stride=2,max_mel_len=1024,batch_size=args.batch_size,
                          device=device,num_masked_steps=4)
            else:
                from harmonizer.structured_decode import evaluate_structured
                pred=evaluate_structured(ema.ema,valid_sub,device=device,batch_size=args.batch_size)
            m=evaluate_predictions(native_sub,project_predictions(native_sub,pred),stride=1) if quarter else evaluate_predictions(valid_sub,pred,stride=2)
            score=.4*m['chroma_f1']+.3*m['majmin_acc']+.2*m['exact_acc']+.1*m['hr_f1_tol2']
            row['valid_freegen']=m; row['selection_score']=score
            if score>best:
                best=score; torch.save(checkpoint(ep),run/'best.pt')
        row['epoch_seconds']=time.monotonic()-t0
        hist.append(row); save_json(run/'history.json',hist)
        ck=checkpoint(ep); ck.update(optimizer=opt.state_dict(), random=random.getstate(),
             numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
        torch.save(ck,run/'last.tmp'); (run/'last.tmp').replace(run/'last.pt')
        print(f'{name} ep{ep}/{args.epochs} {row["epoch_seconds"]:.1f}s train_full={row["train_full_mask"]["total"]:.4f} valid_full={row["valid_full_mask"]["total"]:.4f} score={row.get("selection_score")} best={best:.5f}',flush=True)
    ck=torch.load(run/'best.pt',map_location=device); ema.ema.load_state_dict(ck['model_state_dict'])
    if args.arch=='masked':
        pred,_=evaluate_model_on_songs(ema.ema,valid,model_type='masked',chord_stride=2,
                  max_mel_len=max(s['T'] for s in valid)+2,batch_size=args.batch_size,
                  device=device,num_masked_steps=12)
    else:
        from harmonizer.structured_decode import evaluate_structured
        pred=evaluate_structured(ema.ema,valid,device=device,batch_size=args.batch_size)
    m=evaluate_predictions(native_valid,project_predictions(native_valid,pred),stride=1) if quarter else evaluate_predictions(valid,pred,stride=2)
    save_json(run/'valid_full_metrics.json',m)
    print(f'{name} DONE best_epoch={ck["epoch"]} '+json.dumps(m),flush=True)


if __name__=='__main__': main()
