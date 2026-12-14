"""Common metrics: separate actual changes, reattacks, and inversion frames."""
import numpy as np

from harmonizer.metrics import _boundary_f1,evaluate_predictions,upsample_predictions_to_16th
from harmonizer.vocab import NO_CHORD_ID,CHORD_CHROMA_MATRIX


def counts(song,pred,stride=2):
    c=np.asarray(pred['chord_id']); b=np.asarray(pred.get('chord_bass',np.where(c<312,c//26,12)))
    on=np.asarray(pred.get('chord_onset',np.zeros_like(c)))
    c,b,on=upsample_predictions_to_16th(c,b,on,song['T'],stride)
    g=np.asarray(song['chord_id']); gb=np.asarray(song['chord_bass'])
    active=g<312; pr=np.where(c<312,c//26,12); gr=np.where(g<312,g//26,12)
    inv=active&(gb!=gr)&(gb<12)
    chroma=np.asarray(CHORD_CHROMA_MATRIX)[c]
    gc=song['chord_chroma']; den=chroma.sum(-1)+gc.sum(-1)
    cf=2*(chroma*gc).sum(-1)/np.maximum(den,1)
    pc=np.zeros(len(c),np.int8); pc[1:]=(c[1:]!=c[:-1])
    gt=np.zeros(len(g),np.int8); gt[1:]=(g[1:]!=g[:-1])
    # The beginning is not a detected transition and cannot inflate F1.
    e=_boundary_f1(pc,gt,0); t=_boundary_f1(pc,gt,2)
    both=active&(song['mel_pc']<12)&(c<312)
    melody=song['mel_pc'][both].astype(int)
    ct=chroma[both][np.arange(int(both.sum())),melody].sum()
    return dict(n=int(active.sum()),root=int(((pr==gr)&active).sum()),
        exact=int(((c==g)&active).sum()),bass=int(((b==gb)&active).sum()),
        chroma=float(cf[active].sum()),inv_n=int(inv.sum()),inv_ok=int(((b==gb)&inv).sum()),
        pred_inv=int(((b!=pr)&active&(b<12)).sum()),
        change_tp=int(e[0]),change_pred=int(e[1]),change_gt=int(e[2]),
        change_tol2_tp=int(t[0]),melody_n=int(both.sum()),melody_ct=int(ct))


def aggregate(rows):
    total={k:sum(r[k] for r in rows) for k in rows[0]} if rows else {}
    def frac(a,b): return total.get(a,0)/max(1,total.get(b,0))
    out={f'{k}_acc':frac(k,'n') for k in ['root','exact','bass']}
    out.update(chroma_f1=frac('chroma','n'),inversion_bass_acc=frac('inv_ok','inv_n'),
        predicted_inversion_rate=frac('pred_inv','n'),melody_chord_tone_rate=frac('melody_ct','melody_n'))
    denom=max(1,total.get('change_pred',0)+total.get('change_gt',0))
    out.update(change_f1=2*total.get('change_tp',0)/denom,
        change_f1_tol2=2*total.get('change_tol2_tp',0)/denom)
    return out


def evaluate(songs,predictions,stride=2):
    rows=[counts(s,p,stride) for s,p in zip(songs,predictions)]
    m=evaluate_predictions(songs,predictions,stride=stride)
    m.update(aggregate(rows))
    groups={}
    for name,meter in [('6_8',3),('3_4',1),('4_4',0),('non4_4',None)]:
        ids=[i for i,s in enumerate(songs) if (np.all(s['meter_ids']==meter) if meter is not None
                                               else not np.all(s['meter_ids']==0))]
        groups[name]=dict(n_songs=len(ids),**aggregate([rows[i] for i in ids]))
    m['meter_groups']=groups
    return m,rows


def paired_cluster_bootstrap(rows_a,rows_b,artists,reps=4000,seed=2026):
    """Paired micro-metric difference CI, resampling whole artist clusters."""
    keys=list(rows_a[0]); names=sorted(set(artists)); index={a:i for i,a in enumerate(names)}
    a=np.zeros((len(names),len(keys))); b=np.zeros_like(a)
    for artist,ra,rb in zip(artists,rows_a,rows_b):
        j=index[artist]; a[j]+=[ra[k] for k in keys]; b[j]+=[rb[k] for k in keys]
    rng=np.random.default_rng(seed); diffs={}
    for _ in range(reps):
        draw=rng.integers(len(names),size=len(names))
        ma=aggregate([dict(zip(keys,a[draw].sum(0)))]); mb=aggregate([dict(zip(keys,b[draw].sum(0)))])
        for k in ma: diffs.setdefault(k,[]).append(mb[k]-ma[k])
    return {k:dict(delta=float(aggregate(rows_b)[k]-aggregate(rows_a)[k]),
                  ci95=list(map(float,np.quantile(v,[.025,.975])))) for k,v in diffs.items()}
