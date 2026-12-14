"""Equivariant melody harmonizer with explicitly supervised label changes.

The neural network sees only melody at generation. A single fully masked chord
pass yields emissions for a separate global sequence decoder. Unlike annotated
onsets, the change target does not count repetitions of the same chord.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .equiharm_masked import EquiHarmMasked
from ..vocab import NO_BASS_ID, NUM_QUALITIES


class EquiHarmStructured(EquiHarmMasked):
    def __init__(self, cfg):
        super().__init__(cfg)
        d = cfg.d_fiber
        # Mean and max pooling are invariant to transposition. Timing is also
        # invariant; retain within-stride detail rather than averaging it away.
        self.change_head = nn.Sequential(nn.Linear(2*d+27*cfg.chord_stride,d),
                                         nn.SiLU(),nn.Linear(d,1))

    def melody_outputs(self, batch):
        enc, key = self.encode_melody(batch['mel_pc'],batch['mel_prev_iv'],
            batch['mel_next_iv'],batch['scalar_feats'],batch['meter_ids'],
            mel_pad_mask=batch['mel_pad_mask'])
        b,t = enc.shape[:2]
        masked = torch.full((b,t),self.MASK_CHORD_ID,device=enc.device,dtype=torch.long)
        bass = torch.full_like(masked,NO_BASS_ID)
        out = self.decode_masked(enc,masked,bass,batch['chord_pad_mask'])
        h=out['dec_h']
        timing=batch['scalar_feats'][:,:t*self.cfg.chord_stride].reshape(b,t,-1)
        pool=torch.cat([h.mean(2),h.max(2).values,timing],-1)
        out['change_logits']=self.change_head(pool).squeeze(-1)
        out['key_logits']=key
        return out

    def forward(self,batch,span_mask=None):
        out=self.melody_outputs(batch)
        out['span_mask']=~batch['chord_pad_mask']
        out['bass_logits']=self.bass_head(out['dec_h'],batch['chord_id'])
        return out

    def compute_loss(self,batch,out,**kwargs):
        base,stats=super().compute_loss(batch,out,**kwargs)
        target=(batch['chord_id'][:,1:]!=batch['chord_id'][:,:-1]).float()
        valid=~(batch['chord_pad_mask'][:,1:] | batch['chord_pad_mask'][:,:-1])
        change=F.binary_cross_entropy_with_logits(out['change_logits'][:,1:][valid],
                    target[valid],pos_weight=out['change_logits'].new_tensor(3.)) if valid.any() else base*0
        # An auxiliary root loss gives common roots evidence across rare types,
        # retaining the full joint root/quality vocabulary in the frame head.
        logits=out['chord_313_logits'].float()
        root=torch.cat([torch.logsumexp(logits[...,:312].reshape(*logits.shape[:2],12,NUM_QUALITIES),-1),
                        logits[...,312:]],-1)
        root_target=torch.where(batch['chord_id']<312,batch['chord_id']//NUM_QUALITIES,12)
        root_loss=F.cross_entropy(root[~batch['chord_pad_mask']],root_target[~batch['chord_pad_mask']])
        total=base+1.5*change+.5*root_loss
        stats.update(total=float(total.item()),change=float(change.item()),root=float(root_loss.item()))
        return total,stats
