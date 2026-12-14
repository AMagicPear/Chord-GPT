"""Beat-packed equivariant encoder with distinct within-beat chord decisions."""
import torch
from torch import nn
from torch.nn import functional as F

from .equiharm_structured import EquiHarmStructured
from .layers import RMSNorm


class EquiHarmPacked(EquiHarmStructured):
    PACK_FRAMES=4
    def __init__(self,cfg):
        if cfg.chord_stride!=2 or cfg.n_dec_layers!=0:
            raise ValueError('Packed model uses chord_stride=2 and n_dec_layers=0')
        super().__init__(cfg)
        d=cfg.d_fiber
        f=self.PACK_FRAMES;self.slots=f//cfg.chord_stride
        # Remove unused masked-decoder parameters from the model entirely.
        del self.chord_state_emb,self.dec_fuse,self.dec_blocks,self.dec_norm,self.downsample
        self.pack=nn.Sequential(nn.Linear(f*d,d),nn.SiLU(),RMSNorm(d))
        self.unpack=nn.Sequential(nn.Linear(d,self.slots*d),nn.SiLU())
        self.output_norm=RMSNorm(d)

    def melody_outputs(self,batch):
        x=self.mel_input(batch['mel_pc'],batch['mel_prev_iv'],batch['mel_next_iv'],
                         batch['scalar_feats'],batch['meter_ids'])
        f=self.PACK_FRAMES
        b,t,p,d=x.shape;extra=(-t)%f;beats=(t+extra)//f
        x=x.masked_fill(batch['mel_pad_mask'][...,None,None],0)
        x=F.pad(x,(0,0,0,0,0,extra))
        mask=F.pad(batch['mel_pad_mask'],(0,extra),value=True).reshape(b,beats,f).all(-1)
        # Concatenation preserves the order and detail of all four native frames.
        x=x.reshape(b,beats,f,p,d).permute(0,1,3,2,4).reshape(b,beats,p,f*d)
        x=self.pack(x);cos,sin=self._get_rope(beats,x.device)
        for block in self.enc_blocks:x=block(x,cos,sin,pad_mask=mask)
        x=self.enc_norm(x)
        tc=batch['chord_pad_mask'].shape[1]
        h=self.unpack(x).reshape(b,beats,p,self.slots,d).permute(0,1,3,2,4).reshape(b,self.slots*beats,p,d)[:,:tc]
        h=self.output_norm(h)
        pool=torch.cat([h.mean(2),h.max(2).values],-1)
        logits=torch.cat([self.chord_head(h).flatten(-2),self.nc_logit_head(pool)],-1)
        timing=batch['scalar_feats'][:,:tc*2].reshape(b,tc,-1)
        return dict(dec_h=h,chord_313_logits=logits,chord_312_logits=logits[...,:312],
            action_logits=self.action_head(pool),chroma_logits=self.chroma_head(h).squeeze(-1),
            key_logits=self.key_head(h).flatten(-2),
            change_logits=self.change_head(torch.cat([pool,timing],-1)).squeeze(-1))


class EquiHarmQuarter(EquiHarmPacked):
    """Eight melody frames and four chord slots per physical quarter note."""
    PACK_FRAMES=8
