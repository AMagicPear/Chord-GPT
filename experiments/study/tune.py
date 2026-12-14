"""VALID-only decoder calibration using cached melody-only neural evidence."""
import argparse
import itertools
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from harmonizer.data import HarmonizationDataset,collate_harmonization_batch,load_or_build_split
from harmonizer.harmonize_cli import load_checkpoint_model
from harmonizer.metrics import _boundary_f1
from harmonizer.structured_decode import fit_transition_prior,fit_key_prior,key_chord_evidence,pooled_key_chord_evidence,viterbi_path,StructuredDecodeConfig
from harmonizer.vocab import CHORD_CHROMA_MATRIX,QUALITY_TO_TRIAD_ID
from .train import save_json,subset
from .data import load_study_split
from .quarter import load_quarter_split,native_path_indices,TIME_UNIT


@torch.no_grad()
def collect(model,songs,batch_size=32,key_prior=None):
    device=next(model.parameters()).device
    order=sorted(range(len(songs)),key=lambda i:songs[i]['T'])
    ds=HarmonizationDataset([songs[i] for i in order],max_mel_len=max(s['T'] for s in songs)+2,
                           chord_stride=model.cfg.chord_stride,augment_transpose=False,random_crop=False)
    rows=[None]*len(songs)
    for start in range(0,len(ds),batch_size):
        items=[ds[i] for i in range(start,min(start+batch_size,len(ds)))]
        batch={k:v.to(device) for k,v in collate_harmonization_batch(items).items()}
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            out=model.melody_outputs(batch)
        lp=out['chord_313_logits'].float().log_softmax(-1).cpu().numpy()
        change=out['change_logits'].float().cpu().numpy()-np.log(3.)
        keylp=key_chord_evidence(out['key_logits'],key_prior).cpu().numpy() if key_prior is not None else None
        pooledlp=pooled_key_chord_evidence(out['key_logits'],batch['chord_pad_mask'],key_prior).cpu().numpy() if key_prior is not None else None
        for b,item in enumerate(items):
            n=len(item['chord_id']); rows[order[start+b]]=dict(lp=lp[b,:n],change=change[b,:n])
            if keylp is not None:rows[order[start+b]]['key_lp']=keylp[b,:n]
            if pooledlp is not None:rows[order[start+b]]['pooled_key_lp']=pooledlp[b]
    return rows


def fast_score(songs,rows,config,prior):
    chroma=np.asarray(CHORD_CHROMA_MATRIX,np.float32)
    triad=np.array(list(QUALITY_TO_TRIAD_ID)+[-1])
    roots=exacts=majs=frames=0; cf=0.; tp=preds=gts=0
    for song,row in zip(songs,rows):
        lp=row['lp'].copy()
        if config.key_weight:lp+=config.key_weight*row['key_lp']
        if config.pooled_key_weight:lp+=config.pooled_key_weight*row['pooled_key_lp']
        if config.melody_weight:
            mel=row['mel'] if 'mel' in row else song['mel_pc'][:len(lp)*2].reshape(-1,2)
            evidence=np.zeros_like(lp)
            for j in range(2):
                pc=mel[:,j]; active=pc<12
                evidence[active]+=chroma[:,pc[active]].T
            lp+=config.melody_weight*evidence/np.maximum(1,(mel<12).sum(-1,keepdims=True))
        path=viterbi_path(lp,row['change'],config,prior)
        path=path[row['native_indices']] if 'native_indices' in row else np.repeat(path,2)[:song['T']]
        if len(path)<song['T']: path=np.r_[path,path[-1]]
        g=song['chord_id']; mask=g<312; n=int(mask.sum()); frames+=n
        pr=np.where(path<312,path//26,12); gr=g//26
        roots+=int(((pr==gr)&mask).sum()); exacts+=int(((path==g)&mask).sum())
        pq=np.where(path<312,path%26,26)
        majs+=int(((pr==gr)&(triad[pq]==triad[song['chord_qual']])&mask).sum())
        pc=chroma[path]; gc=song['chord_chroma']
        cf+=float((2*(pc*gc).sum(-1)/np.maximum(1,pc.sum(-1)+gc.sum(-1)))[mask].sum())
        pon=np.r_[0,path[1:]!=path[:-1]]; gon=np.r_[0,g[1:]!=g[:-1]]
        a,b,c=_boundary_f1(pon,gon,2); tp+=a; preds+=b; gts+=c
    m=dict(root_acc=roots/max(1,frames),exact_acc=exacts/max(1,frames),
           majmin_acc=majs/max(1,frames),chroma_f1=cf/max(1,frames),change_f1_tol2=2*tp/max(1,preds+gts))
    m['score']=.4*m['chroma_f1']+.3*m['majmin_acc']+.2*m['exact_acc']+.1*m['change_f1_tol2']
    return m


def _init_search(songs,rows,prior):
    global _search_data
    _search_data=(songs,rows,prior)


def _score_setting(cfg):
    songs,rows,prior=_search_data
    return dict(config=cfg.to_dict(),metrics=fast_score(songs,rows,cfg,prior))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True)
    p.add_argument('--out-dir',required=True); p.add_argument('--n-valid',type=int,default=384)
    p.add_argument('--jobs',type=int,default=1);p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--base-config',help='Freeze other settings and test a whole-melody key mixture against this decoder')
    args=p.parse_args(); torch.set_num_threads(4)
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model,arch,_=load_checkpoint_model(args.checkpoint,device)
    assert arch in ('equiharm_structured','equiharm_packed','equiharm_quarter')
    quarter=model.data_time_unit==TIME_UNIT
    valid=load_study_split('valid',data_path='data/Hooktheory.json.gz',cache_dir='cache/study')
    songs=subset(valid,args.n_valid) if args.n_valid<len(valid) else valid
    model_songs=songs
    if quarter:
        lookup={s['song_id']:s for s in load_quarter_split('valid')}
        model_songs=[lookup[s['song_id']] for s in songs]
    train=load_quarter_split('train') if quarter else load_or_build_split('train',data_path='data/Hooktheory.json.gz',cache_dir='cache/study')
    prior=fit_transition_prior(train); np.save(out/'transition_prior.npy',prior)
    key_prior=fit_key_prior(train);np.save(out/'key_prior.npy',key_prior)
    rows=collect(model,model_songs,batch_size=args.batch_size,key_prior=key_prior)
    if quarter:
        for song,source,row in zip(songs,model_songs,rows):
            row['native_indices']=native_path_indices(song,len(row['lp']))
            row['mel']=source['mel_pc'][:len(row['lp'])*2].reshape(-1,2)
    del model
    print(f'Collected neural evidence for {len(songs)} VALID songs',flush=True)
    pool=ProcessPoolExecutor(max_workers=args.jobs,mp_context=multiprocessing.get_context('spawn'),
        initializer=_init_search,initargs=(songs,rows,prior)) if args.jobs>1 else None
    _init_search(songs,rows,prior)
    def search(configs):
        values=pool.map(_score_setting,configs) if pool else map(_score_setting,configs)
        result=[]
        for value in values:
            result.append(value)
            print(f'Calibrated {len(result)}/{len(configs)} score={value["metrics"]["score"]:.6f}',flush=True)
        return result
    settings=[]
    # A fixed coarse grid; refine only by inspecting VALID results, never TEST.
    if args.base_config:
        base=json.loads(Path(args.base_config).read_text())
        settings=search([StructuredDecodeConfig(**dict(base,pooled_key_weight=w)) for w in [0.,.1,.25,.5,1.]])
    else:
        settings=search([StructuredDecodeConfig(change_weight=w,change_bias=b,transition_weight=pw,melody_weight=fit)
            for w,b,pw,fit in itertools.product([.5,1.,2.],[-1.,0.,1.],[0.,.2,.5],[0.,.3])])
        settings.sort(key=lambda r:r['metrics']['score'],reverse=True)
        # Explicitly reconcile the chord and auxiliary key posteriors, softly.
        # Calibrate on VALID; weights may remain zero if the prior does not help.
        settings+=search([StructuredDecodeConfig(**dict(item['config'],key_weight=weight))
            for item in settings[:6] for weight in [.1,.25,.5]])
    settings.sort(key=lambda r:r['metrics']['score'],reverse=True)
    # Check that candidate pruning is not hiding a better whole-phrase path.
    # Keep every result in the audit trail, including the exhaustive vocabulary.
    finalists=settings[:3]
    settings+=search([StructuredDecodeConfig(**dict(item['config'],top_k=k))
        for item in finalists for k in [12,0]])
    if pool:pool.shutdown()
    settings.sort(key=lambda r:r['metrics']['score'],reverse=True)
    save_json(out/'decoder_search.json',dict(checkpoint=args.checkpoint,split='VALID',
        song_ids=[s['song_id'] for s in songs],results=settings))
    save_json(out/'decoder.json',settings[0]['config'])
    print(json.dumps(settings[:5],indent=2),flush=True)


if __name__=='__main__': main()
