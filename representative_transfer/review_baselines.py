"""Matched-budget baselines, inferred caps, contrast stress test, and figure."""
import csv
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist

from compare_signed_transfer import A, B, KX, NTRIAL, PHASE, Q, REP, TARGETS, X

OUT = Path(__file__).resolve().parent
SEED = 20261224
TOTAL = 1_200_000
AB = np.r_[A, B]
BT = TARGETS[1]
JOINT = np.r_[*TARGETS]
T = .3
MU = -np.cos(2*T)
WEIGHT = np.where(REP == 0, np.cos(T)**2, np.sin(T)**2)
SIGNED = np.where(REP == 0, 1, -1) * WEIGHT * (1-np.cos(PHASE))
RNG = np.random.default_rng(SEED)


def sample(indices, count, visibility=1.0):
    return RNG.binomial(count, (1+visibility*np.sin(PHASE[indices]))/2,
                        size=(NTRIAL, len(indices)))


def phase_intervals(observed, n, delta, method, visibility=(1, 1)):
    alpha = delta/observed.shape[1]
    if method == "Hoeffding":
        radius = np.sqrt(2*np.log(2/alpha)/n)
        center = 2*observed/n-1
        lo, hi = center-radius, center+radius
    else:
        lower = beta_dist.ppf(alpha/2, np.maximum(observed,1), n-observed+1)
        upper = beta_dist.ppf(1-alpha/2, observed+1, np.maximum(n-observed,1))
        lo = 2*np.where(observed==0,0,lower)-1
        hi = 2*np.where(observed==n,1,upper)-1
    vmin, vmax = visibility
    lo = np.minimum(lo/vmin,lo/vmax)
    hi = np.maximum(hi/vmin,hi/vmax)
    lo,hi = np.maximum(lo,-np.sin(Q)),np.minimum(hi,np.sin(Q))
    ok = np.all(lo <= hi,axis=1)
    return np.arcsin(np.clip(lo,-1,1)), np.arcsin(np.clip(hi,-1,1)), ok


def transfer(anchors, intervals, targets, slope, offset=0):
    lo, hi, ok = intervals
    # Include anchors to check pairwise compatibility, then return scored targets.
    sites = np.r_[targets,anchors]
    d = (np.asarray(slope).reshape(-1,1,1)*np.abs(X[sites,None]-X[anchors]) +
         np.asarray(offset).reshape(-1,1,1)*(REP[sites,None]!=REP[anchors]))
    lower = np.maximum(-Q,(lo[:,None,:]-d).max(axis=2))
    upper = np.minimum(Q,(hi[:,None,:]+d).min(axis=2))
    return lower[:,:len(targets)],upper[:,:len(targets)],ok & np.all(lower<=upper+1e-12,axis=1)


def characterize(intervals):
    lo, hi, valid = intervals
    design = np.c_[1-REP, REP, X]
    normals = np.r_[design[AB], -design[AB]]
    rhs = np.c_[hi, -lo]
    triples = np.array(list(combinations(range(len(normals)),3)))
    matrices = normals[triples]
    keep = np.abs(np.linalg.det(matrices))>1e-10
    triples, inverse = triples[keep], np.linalg.inv(matrices[keep])
    slope = np.full(NTRIAL,np.nan)
    offset = slope.copy()
    low = np.full((NTRIAL,len(BT)),np.nan)
    high = low.copy()
    for j in np.flatnonzero(valid):
        verts = np.einsum("ijk,ik->ij",inverse,rhs[j,triples])
        verts = verts[np.all(verts@normals.T<=rhs[j]+1e-10,axis=1)]
        if len(verts):
            slope[j]=np.max(np.abs(verts[:,2]))
            offset[j]=np.max(np.abs(verts[:,0]-verts[:,1]))
            endpoints=verts@design[BT].T
            low[j],high[j]=endpoints.min(axis=0),endpoints.max(axis=0)
    return slope, offset, (low,high,np.isfinite(slope))


def analyze(bounds, targets, assumed_visibility=(1,1), actual_visibility=1):
    lo,hi,ok=bounds
    near=np.where((lo<=0)&(hi>=0),0,np.minimum(abs(lo),abs(hi)))
    low_abs=WEIGHT[targets]*(1-np.cos(near))
    high_abs=WEIGHT[targets]*(1-np.cos(np.maximum(abs(lo),abs(hi))))
    low_bias=np.where(REP[targets]==0,low_abs,-high_abs)
    high_bias=np.where(REP[targets]==0,high_abs,-low_abs)
    vmin,vmax=assumed_visibility
    corners=np.stack([v*(MU+x)-MU for v in (vmin,vmax) for x in (low_bias,high_bias)])
    lower,upper=corners.min(axis=0),corners.max(axis=0)
    truth=actual_visibility*(MU+SIGNED[targets])-MU
    cap=np.max(np.maximum(abs(lower),abs(upper)),axis=1)
    half=np.max((upper-lower)/2,axis=1)
    cover=ok & np.all((lower<=truth+1e-12)&(upper>=truth-1e-12),axis=1)
    return dict(compatible=int(ok.sum()),coverage=int(cover.sum()),
                median_cap=float(np.median(cap[ok])),
                median_half=float(np.median(half[ok])),
                max_true_bias=float(abs(truth).max()))


def record(rows, category, design, method, stats, **extra):
    rows.append(dict(study=category,design=design,method=method,**stats,**extra))


def run():
    rows=[]
    baseline = [
        ("A only", A, 400_000, .02, True),
        ("A and B", AB, 200_000, .02, True),
        ("B only: 3 anchors", B, 400_000, 0, True),
        ("B only: 18, schedule model", BT, TOTAL//18, 0, True),
        ("B only: 18, direct", BT, TOTAL//18, 0, False),
    ]
    counts={tuple(ids):sample(ids,n) for ids,n in [(A,400000),(AB,200000),(B,400000),(BT,TOTAL//18)]}
    for method in ("Hoeffding","Exact binomial"):
        for design,ids,n,offset,uses_schedule in baseline:
            measured=phase_intervals(counts[tuple(ids)],n,.05,method)
            bounds=transfer(ids,measured,BT,KX,offset) if uses_schedule else measured
            record(rows,"direct baselines",design,method,analyze(bounds,BT),shots=n*len(ids))

    for budget in (TOTAL,10*TOTAL):
        n=budget//6
        slope,offset,result=characterize(phase_intervals(sample(AB,n),n,.05,"Hoeffding"))
        record(rows,"cap characterization","six anchors","Hoeffding",analyze(result,BT),
               shots=budget,median_kx=float(np.nanmedian(slope)),median_kr=float(np.nanmedian(offset)),
               kr_below_crossover=int(np.sum(offset<=.0225)))
    stage_n=TOTAL//12
    slope,offset,fit=characterize(phase_intervals(sample(AB,stage_n),stage_n,.025,"Hoeffding"))
    for design,ids,n in (("Stage 2: A only",A,2*stage_n),("Stage 2: A and B",AB,stage_n)):
        lo,hi,ok=phase_intervals(sample(ids,n),n,.025,"Hoeffding")
        bounds=transfer(ids,(lo,hi,ok&fit[2]),BT,slope,offset)
        record(rows,"end to end",design,"Hoeffding",analyze(bounds,BT),shots=TOTAL,
               median_kx=float(np.nanmedian(slope)),median_kr=float(np.nanmedian(offset)),
               kr_below_crossover=int(np.sum(offset<=.0225)))

    for d,r in ((.001,.001),(.01,.005)):
        visibility=(1-d)*(1-2*r)
        observations=sample(AB,200000,visibility)
        for assumption,band in (("ignored",(1,1)),("known",(visibility,visibility)),
                                ("bounded",(visibility-.0005,visibility+.0005))):
            intervals=phase_intervals(observations,200000,.05,"Hoeffding",band)
            bounds=transfer(AB,intervals,BT,KX,.02)
            record(rows,"contrast",assumption,"Hoeffding",
                   analyze(bounds,BT,band,visibility),shots=TOTAL,contrast=visibility,
                   dephasing_loss=d,readout_flip=r)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/"review_baselines_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    comparison_plot()


def comparison_plot():
    with (OUT/"signed_summary.csv").open() as f:
        data=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,3,figsize=(10,3.05),layout="constrained")
    for design,color in (("A only","#2166ac"),("A and B","#b2182b")):
        sel=[r for r in data if r["study"]=="offset" and r["design"]==design
             and r["method"]=="Lipschitz" and r["t"]=="0.3" and r["targets"]=="B"
             and float(r["parameter"])>=.02]
        for ax,key in zip(axes,("median_cap","median_halfwidth")):
            ax.plot([float(r["parameter"]) for r in sel],[1e4*float(r[key]) for r in sel],
                    "-o",color=color,label=design,ms=3)
        for option,marker in (("ignored","o"),("allowance","s")):
            sel=[r for r in data if r["study"]=="mismatch" and r["design"]==design
                 and r["method"]==option and r["targets"]=="both"]
            k=np.array([int(r["signed_coverage"]) for r in sel])
            p=k/NTRIAL
            z=1.95996398454
            center=(p+z*z/(2*NTRIAL))/(1+z*z/NTRIAL)
            margin=z*np.sqrt(p*(1-p)/NTRIAL+z*z/(4*NTRIAL**2))/(1+z*z/NTRIAL)
            errors=np.maximum(0,[p-np.maximum(0,center-margin),np.minimum(1,center+margin)-p])
            axes[2].errorbar([float(r["parameter"]) for r in sel],p,errors,
                             fmt=marker+"-",color=color,ms=3,capsize=2,label=f"{design}, {option}")
    for ax,title in zip(axes,("(a) B raw bias cap","(b) B residual half-width","(c) Joint signed coverage")):
        ax.set_title(title,fontsize=10,loc="left")
        ax.grid(alpha=.2)
    for ax in axes[:2]:
        ax.set_xlabel("Declared offset cap (rad)")
        ax.set_ylabel("Median worst case (×10⁻⁴)")
    axes[0].legend(fontsize=7)
    axes[2].set_xlabel("Probe phase underreport (rad)")
    axes[2].set_ylabel("Fraction of trials")
    axes[2].legend(fontsize=6,loc="center right")
    fig.savefig(OUT/"review_figure.pdf",metadata={"CreationDate":None})
    plt.close(fig)


if __name__=="__main__":
    run()
