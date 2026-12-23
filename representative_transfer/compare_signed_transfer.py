"""Paired allocation study with signed bias intervals and phase sharing stress test."""
import csv
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
SEED = 20261223
NTRIAL = 400
BLOCK = 200_000
Q = np.pi / 4
KX = .03
TOL = 3e-4
GRID = (.01, .02, .03, .04, .06)
ANGLES = (.3, np.pi / 4, np.pi / 2 - .3)
X = np.tile(np.linspace(0, 1, 21), 2)
REP = np.repeat([0, 1], 21)
PHASE = .02 + KX * X + .02 * REP
A, B = np.array([0, 10, 20]), np.array([21, 31, 41])
TARGETS = (np.setdiff1d(np.arange(21), A), np.setdiff1d(np.arange(21, 42), B))


def intervals(counts, n, allowance=0):
    radius = np.sqrt(2 * np.log(2 * counts.shape[1] / .05) / n)
    mean = 2 * counts / n - 1
    lo = np.maximum(-np.sin(Q), mean - radius)
    hi = np.minimum(np.sin(Q), mean + radius)
    valid = np.all(lo <= hi, axis=1)
    return (np.maximum(-Q, np.arcsin(np.clip(lo, -1, 1)) - allowance),
            np.minimum(Q, np.arcsin(np.clip(hi, -1, 1)) + allowance), valid)


def envelope(anchors, lo, hi, valid, cap):
    d = KX * np.abs(X[:, None] - X[anchors]) + cap * (REP[:, None] != REP[anchors])
    lower = np.maximum(-Q, np.max(lo[:, None] - d, axis=2))
    upper = np.minimum(Q, np.min(hi[:, None] + d, axis=2))
    return lower, upper, valid & np.all(lower <= upper + 1e-12, axis=1)


def affine(anchors, lo, hi, valid, cap):
    """Enumerate the vertices of the bounded three-parameter anchor polytope."""
    design = np.c_[1-REP, REP, X]
    anchor_design = design[anchors]
    slope_offset = np.array([[0, 0, 1], [1, -1, 0]])
    edges = design[[0,20,21,41]]
    normals = np.r_[anchor_design, -anchor_design, slope_offset, -slope_offset, edges, -edges]
    rhs = np.c_[hi, -lo, np.tile([KX,cap,KX,cap]+[Q]*8, (len(lo),1))]
    triples = np.array(list(combinations(range(len(normals)), 3)))
    blocks = normals[triples]
    good = np.abs(np.linalg.det(blocks)) > 1e-10
    triples, inverse = triples[good], np.linalg.inv(blocks[good])
    lower, upper = np.full((len(lo),len(X)), np.nan), np.full((len(lo),len(X)), np.nan)
    ok = np.zeros(len(lo), dtype=bool)
    for j in np.flatnonzero(valid):
        vertices = np.einsum("ijk,ik->ij", inverse, rhs[j,triples])
        vertices = vertices[np.all(vertices @ normals.T <= rhs[j]+1e-10, axis=1)]
        if len(vertices):
            values = vertices @ design.T
            lower[j], upper[j], ok[j] = values.min(axis=0), values.max(axis=0), True
    return lower, upper, ok


def draws(rng, probe_shift):
    probs = (1 + np.sin(PHASE - probe_shift))/2
    a_counts = rng.binomial(BLOCK, probs[A], size=(NTRIAL,2,3))
    b_counts = rng.binomial(BLOCK, probs[B], size=(NTRIAL,3))
    return (("A only", A, a_counts.sum(axis=1), 2*BLOCK),
            ("A and B", np.r_[A,B], np.c_[a_counts[:,0],b_counts], BLOCK))


def score(lo, hi, ok, t, target):
    w = np.where(REP == 0, np.cos(t)**2, np.sin(t)**2)
    near = np.where((lo <= 0) & (hi >= 0),0,np.minimum(np.abs(lo),np.abs(hi)))
    far = np.maximum(np.abs(lo),np.abs(hi))
    low_abs = w*(1-np.cos(near))
    high_abs = w*(1-np.cos(far))
    # On A the signed bias interval is [low_abs,high_abs]; on B it is
    # [-high_abs,-low_abs]. Both have the half-width computed here.
    actual = w*(1-np.cos(PHASE))
    included = np.all((low_abs[:,target] <= actual[target]+1e-12) &
                      (actual[target] <= high_abs[:,target]+1e-12),axis=1) & ok
    cap = np.max(high_abs[:,target],axis=1)
    half = np.max((high_abs-low_abs)[:,target]/2,axis=1)
    cap_pass = (cap <= TOL) & ok
    return included, cap_pass, cap, half, float(actual[target].max())


def row(tag, design, method, parameter, t, target_name, result, ok):
    included, passes, cap, half, actual = result
    return dict(study=tag, design=design, method=method, parameter=parameter, t=t,
                targets=target_name, repetitions=NTRIAL, compatible=int(ok.sum()),
                signed_coverage=int(included.sum()), tolerance_count=int(passes.sum()),
                median_cap=float(np.median(cap[ok])) if ok.any() else "",
                median_halfwidth=float(np.median(half[ok])) if ok.any() else "",
                max_true_bias=actual)


def run():
    rng = np.random.default_rng(SEED)
    summaries, trials = [], []
    for name, anchors, counts, n in draws(rng,0):
        for cap in GRID:
            measured = intervals(counts,n)
            outer = envelope(anchors,*measured,cap)
            inner = affine(anchors,*measured,cap)
            jointly = inner[2]
            assert np.all(outer[2][jointly])
            assert np.all(inner[0][jointly] >= outer[0][jointly]-1e-9)
            assert np.all(inner[1][jointly] <= outer[1][jointly]+1e-9)
            for method, (lo,hi,ok) in (("Lipschitz",outer),("affine",inner)):
                for t in ANGLES:
                    for target_name, target in zip(("A","B","both"),(*TARGETS,np.r_[*TARGETS])):
                        result=score(lo,hi,ok,t,target)
                        record=row("offset",name,method,cap,t,target_name,result,ok)
                        summaries.append(record)
                        add_trials(trials,record,result,ok)

    for mismatch in (0.,.005,.01,.02):
        for name, anchors, counts, n in draws(rng,mismatch):
            for corrected in (False,True):
                lo,hi,ok=envelope(anchors,*intervals(counts,n,mismatch if corrected else 0),.02)
                for target_name,target in zip(("A","B","both"),(*TARGETS,np.r_[*TARGETS])):
                    result=score(lo,hi,ok,.3,target)
                    record=row("mismatch",name,"allowance" if corrected else "ignored",
                               mismatch,.3,target_name,result,ok)
                    summaries.append(record)
                    add_trials(trials,record,result,ok)
    write("signed_summary.csv",summaries)
    write("signed_trials.csv",trials)
    figure(summaries)


def add_trials(trials, record, result, ok):
    keys = ("study","design","method","parameter","t","targets")
    identity = {key:record[key] for key in keys}
    covered, passes, cap, half, _ = result
    for j in range(len(ok)):
        trials.append(dict(**identity, repetition=j+1, compatible=int(ok[j]),
                           signed_coverage=int(covered[j]), tolerance_met=int(passes[j]),
                           cap=cap[j] if ok[j] else "", halfwidth=half[j] if ok[j] else ""))


def write(name, rows):
    with (OUT/name).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure(rows):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), layout="constrained")
    for i, (design,color) in enumerate((("A only","#2166ac"),("A and B","#b2182b"))):
        for method, style in (("Lipschitz","-"),("affine","--")):
            matched = [r for r in rows if r["study"]=="offset" and r["parameter"]>=.02
                       and (r["design"],r["method"],r["t"],r["targets"])==(design,method,.3,"B")]
            for ax,key in zip(axes,("median_cap","median_halfwidth")):
                ax.plot([r["parameter"] for r in matched],
                        [1e4*r[key] for r in matched],style,color=color,marker="o",
                        label=f"{design}, {method}")
        for method, style in (("ignored","-"),("allowance","--")):
            stress=[r for r in rows if r["study"]=="mismatch"
                    and (r["design"],r["method"],r["targets"])==(design,method,"both")]
            axes[2].plot([r["parameter"] for r in stress],
                         [r["signed_coverage"]/NTRIAL for r in stress],style,
                         color=color,marker="o",label=f"{design}, {method}")
    axes[0].axhline(1e4*TOL,color=".6",linestyle=":",label="Bias tolerance")
    for ax,title in zip(axes,("a   B bias cap","b   B residual half-width","c   A and B signed coverage")):
        ax.set_title(title,loc="left",fontsize=10)
        ax.grid(alpha=.2)
    for ax in axes[:2]:
        ax.set_xlabel("Declared offset cap")
        ax.set_ylabel("Median worst case (×10⁻⁴)")
    axes[0].legend(fontsize=6)
    axes[2].set_xlabel("Probe phase underreport (rad)")
    axes[2].set_ylabel("Fraction of paired trials")
    axes[2].set_ylim(-.04,1.04)
    axes[2].legend(fontsize=6,loc="center right")
    fig.savefig(OUT/"signed_transfer.pdf",metadata={"CreationDate":None})
    plt.close(fig)


if __name__ == "__main__":
    run()
