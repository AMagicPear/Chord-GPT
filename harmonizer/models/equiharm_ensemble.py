"""Probability averaging of independently trained structured harmonizers."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class EquiHarmStructuredEnsemble(nn.Module):
    def __init__(self,members,weights=None):
        super().__init__()
        if not members:raise ValueError('An ensemble needs at least one member')
        self.models=nn.ModuleList(members);self.cfg=members[0].cfg
        if any(m.cfg.to_dict()!=self.cfg.to_dict() for m in members):
            raise ValueError('Ensemble members must share architecture and output clock')
        units={getattr(m,'data_time_unit','notated_beat') for m in members}
        if len(units)!=1:raise ValueError('Ensemble members have different time units')
        self.data_time_unit=units.pop();self.ensemble_members=len(members)
        weights=torch.as_tensor(weights if weights is not None else [1.]*len(members),dtype=torch.float32)
        if weights.shape!=(len(members),) or not torch.isfinite(weights).all() or (weights<=0).any():
            raise ValueError('Ensemble weights must be finite and positive for every member')
        weights=weights/weights.sum();self.ensemble_weights=weights.tolist()
        self.register_buffer('log_weights',weights.log(),persistent=False)

    @property
    def bass_head(self):
        # The shared decoding helper dispatches to predict_bass below.
        return self.models[0].bass_head

    def mixture(self,logits):
        stacked=torch.stack([x.float().log_softmax(-1) for x in logits])
        weights=self.log_weights.reshape(-1,*([1]*(stacked.ndim-1)))
        return torch.logsumexp(stacked+weights,0)

    def melody_outputs(self,batch):
        outputs=[model.melody_outputs(batch) for model in self.models]
        out={key:self.mixture([row[key] for row in outputs])
             for key in ['chord_313_logits','key_logits','action_logits']}
        # Mix calibrated Bernoulli probabilities stably, then restore the
        # training odds correction expected by the existing sequence decoder.
        z=torch.stack([row['change_logits'].float()-math.log(3.) for row in outputs])
        weights=self.log_weights.reshape(-1,*([1]*(z.ndim-1)))
        out['change_logits']=torch.logsumexp(F.logsigmoid(z)+weights,0)-torch.logsumexp(F.logsigmoid(-z)+weights,0)+math.log(3.)
        out['dec_h']=tuple(row['dec_h'] for row in outputs)
        return out

    def predict_bass(self,states,chord_id):
        return self.mixture([model.bass_head(h,chord_id) for model,h in zip(self.models,states)])

    def forward(self,batch):
        return self.melody_outputs(batch)
