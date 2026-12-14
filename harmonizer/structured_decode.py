"""Global chord decoding with change probabilities and optional TRAIN priors."""
from __future__ import annotations

from dataclasses import asdict,dataclass

import numpy as np
import torch

from .data import HarmonizationDataset,collate_harmonization_batch
from .decoding import _predict_bass_from_model
from .vocab import NO_CHORD_ID,NUM_QUALITIES,CHORD_CHROMA_MATRIX


@dataclass
class StructuredDecodeConfig:
    change_weight: float=1.
    change_bias: float=0.
    transition_weight: float=0.
    melody_weight: float=0.
    key_weight: float=0.
    pooled_key_weight: float=0.
    top_k: int=6
    reattack_threshold: float=0.7

    def to_dict(self): return asdict(self)


def fit_transition_prior(songs):
    """P(next quality, root interval | previous quality), transposition invariant.

    Events are actual label changes, not every held frame. A half-count Dirichlet
    prior prevents infinite costs for unseen transitions. Never fit on VALID/TEST.
    """
    counts=np.full((26,12,26),.5,dtype=np.float64)
    for s in songs:
        c=np.asarray(s['chord_id'])
        idx=np.flatnonzero(c[1:]!=c[:-1])+1
        for t in idx:
            a,b=int(c[t-1]),int(c[t])
            if a<312 and b<312:
                counts[a%26,(b//26-a//26)%12,b%26]+=1
    lp=np.log(counts/counts.sum((1,2),keepdims=True))
    # Relative to a uniform alternative; the change bias controls global rate.
    return (lp+np.log(312.)).astype(np.float32)


def fit_key_prior(songs):
    """TRAIN-only P(chord | tonic, mode), with relative roots and smoothing."""
    counts=np.full((7,313),.5,np.float64)
    for song in songs:
        cid=np.asarray(song['chord_id']); tonic=np.asarray(song['key_tonic']); mode=np.asarray(song['key_mode'])
        valid=(tonic>=0)&(tonic<12)&(mode>=0)&(mode<7)
        rel=np.where(cid<312,((cid//26-tonic)%12)*26+cid%26,312)
        np.add.at(counts,(mode[valid],rel[valid]),1)
    probs=counts/counts.sum(-1,keepdims=True)
    table=np.empty((84,313),np.float32)
    ids=np.arange(312)
    for tonic in range(12):
        relative=((ids//26-tonic)%12)*26+ids%26
        for mode in range(7):
            table[tonic*7+mode,:312]=probs[mode,relative]
            table[tonic*7+mode,312]=probs[mode,312]
    return table


def key_chord_evidence(key_logits,prior):
    """Marginalize all keys softly; never force chords to a detected scale."""
    table=torch.as_tensor(prior,device=key_logits.device,dtype=torch.float32)
    return (key_logits.float().softmax(-1)@table).clamp_min(1e-9).log()


def pooled_key_chord_evidence(key_logits,pad_mask,prior):
    """Whole-melody soft key mixture, excluding padding; no forced tonic."""
    table=torch.as_tensor(prior,device=key_logits.device,dtype=torch.float32)
    valid=(~pad_mask).float()[...,None]
    probabilities=(key_logits.float().softmax(-1)*valid).sum(1,keepdim=True)/valid.sum(1,keepdim=True).clamp_min(1)
    return (probabilities@table).clamp_min(1e-9).log()


def transition_matrix(prior,candidates):
    n=len(candidates); mat=np.zeros((n,n),np.float32)
    if prior is not None:
        a=np.asarray(candidates)[:,None]; b=np.asarray(candidates)[None,:]
        active=(a<312)&(b<312)
        vals=prior[np.minimum(a,311)%26,(b//26-a//26)%12,np.minimum(b,311)%26]
        mat=np.where(active,vals,0).astype(np.float32)
    return mat


def viterbi_path(emissions,change_logits,cfg=None,prior=None):
    """Maximize frame evidence + Bernoulli change evidence + transition prior.

    Candidate pruning uses the union of per-frame top-k labels; top_k=0 is
    exhaustive. Complexity is O(T K²), and exact within the candidate set.
    """
    cfg=cfg or StructuredDecodeConfig()
    emissions=np.asarray(emissions,dtype=np.float32)
    t,c=emissions.shape
    if t==0: return np.zeros(0,np.int64)
    if cfg.top_k and cfg.top_k<c:
        cand=np.unique(np.argpartition(emissions,-cfg.top_k,axis=1)[:,-cfg.top_k:])
    else: cand=np.arange(c)
    n=len(cand); e=emissions[:,cand]
    trans=cfg.transition_weight*transition_matrix(prior,cand)
    np.fill_diagonal(trans,-np.inf)
    z=np.asarray(change_logits,dtype=np.float32)+cfg.change_bias
    hold=-np.logaddexp(0,z)*cfg.change_weight
    new=-np.logaddexp(0,-z)*cfg.change_weight
    score=e[0].copy(); back=np.zeros((t,n),np.int32)
    ids=np.arange(n)
    for i in range(1,t):
        costs=score[:,None]+trans+new[i]
        costs[ids,ids]=score+hold[i]
        prev=costs.argmax(0); back[i]=prev
        score=e[i]+costs[prev,ids]
    result=np.zeros(t,np.int64); j=int(score.argmax()); result[-1]=cand[j]
    for i in range(t-1,0,-1): j=int(back[i,j]); result[i-1]=cand[j]
    return result


@torch.no_grad()
def decode_structured_batch(model,batch,cfg=None,prior=None,local=False,key_prior=None):
    cfg=cfg or StructuredDecodeConfig(); model.eval()
    dev=batch['mel_pc'].device
    with torch.autocast(dev.type,dtype=torch.bfloat16,enabled=dev.type=='cuda'):
        out=model.melody_outputs(batch)
    lp=out['chord_313_logits'].float().log_softmax(-1).cpu().numpy()
    if cfg.key_weight or cfg.pooled_key_weight:
        if key_prior is None:raise ValueError('Nonzero key weight requires a TRAIN-fitted key prior')
    if cfg.key_weight:
        lp+=cfg.key_weight*key_chord_evidence(out['key_logits'],key_prior).cpu().numpy()
    if cfg.pooled_key_weight:
        lp+=cfg.pooled_key_weight*pooled_key_chord_evidence(out['key_logits'],batch['chord_pad_mask'],key_prior).cpu().numpy()
    change=out['change_logits'].float().cpu().numpy()
    # BCE positive weighting changes the calibrated prior odds by log(3).
    change-=np.log(3.)
    if cfg.melody_weight:
        chroma=np.asarray(CHORD_CHROMA_MATRIX,np.float32)
        mel=batch['mel_pc'].cpu().numpy()
        stride=model.cfg.chord_stride
        for b in range(len(lp)):
            for i in range(lp.shape[1]):
                notes=mel[b,i*stride:(i+1)*stride]; notes=notes[notes<12]
                if len(notes): lp[b,i]+=cfg.melody_weight*chroma[:,notes].mean(-1)
    pred=torch.full(batch['chord_pad_mask'].shape,NO_CHORD_ID,dtype=torch.long,device=dev)
    for b in range(len(lp)):
        length=int((~batch['chord_pad_mask'][b]).sum())
        path=lp[b,:length].argmax(-1) if local else viterbi_path(lp[b,:length],change[b,:length],cfg,prior)
        pred[b,:length]=torch.as_tensor(path,device=dev)
    with torch.autocast(dev.type,dtype=torch.bfloat16,enabled=dev.type=='cuda'):
        bass=_predict_bass_from_model(model,out['dec_h'],pred)
    onset=torch.zeros_like(pred)
    onset[:,0]=(pred[:,0]<312).long()
    onset[:,1:]=((pred[:,1:]!=pred[:,:-1])&(pred[:,1:]<312)).long()
    # Reattacks are separate from actual label changes; do not inflate the
    # change head's supervision with same-label annotation events.
    reattack=out['action_logits'].float().softmax(-1)[...,1]>cfg.reattack_threshold
    onset=torch.maximum(onset,(reattack&(pred<312)).long())
    return pred,bass,onset,out['key_logits'].argmax(-1)


@torch.no_grad()
def evaluate_structured(model,songs,device=None,batch_size=32,cfg=None,prior=None,local=False,key_prior=None):
    device=device or next(model.parameters()).device
    order=sorted(range(len(songs)),key=lambda i:songs[i]['T'])
    ds=HarmonizationDataset([songs[i] for i in order],max_mel_len=max(s['T'] for s in songs)+2,
                            chord_stride=model.cfg.chord_stride,augment_transpose=False,random_crop=False)
    result=[None]*len(songs)
    for start in range(0,len(ds),batch_size):
        items=[ds[i] for i in range(start,min(start+batch_size,len(ds)))]
        batch={k:v.to(device) for k,v in collate_harmonization_batch(items).items()}
        # Remove reference fields before generation. Length and padding carry
        # no harmonic labels, and are the only target-shaped inputs required.
        safe={k:v for k,v in batch.items() if k in ['mel_pc','mel_prev_iv','mel_next_iv',
              'scalar_feats','meter_ids','mel_pad_mask','chord_pad_mask']}
        pc,pb,po,_=decode_structured_batch(model,safe,cfg,prior,local,key_prior)
        for b,item in enumerate(items):
            n=len(item['chord_id'])
            result[order[start+b]]=dict(chord_id=pc[b,:n].cpu().numpy(),
                chord_bass=pb[b,:n].cpu().numpy(),chord_onset=po[b,:n].cpu().numpy().astype(np.int8))
    return result
