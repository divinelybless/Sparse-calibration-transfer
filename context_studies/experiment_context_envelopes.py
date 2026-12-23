"""All-anchor interval envelopes; explicit type metric and misspecified-L sensitivity.
All means are exact model values; calibration/audit shots are simulated binomials.
Output tables count a certificate only when the full constrained class is nonempty.
"""
from pathlib import Path
import numpy as np,csv,json
OUT=Path(__file__).resolve().parent
Q=np.pi/4; delta=.05;reps=400;ratios=[1/3,.5,2/3,1.,1.5,2.,3.]
rng=np.random.default_rng(20261116)
def intervals(shat,rad):
 lo=np.maximum(-np.sin(Q),shat-rad);hi=np.minimum(np.sin(Q),shat+rad)
 if np.any(lo>hi):return None
 return np.arcsin(lo),np.arcsin(hi)
def envelope(lo,hi,D,L):
 lower=np.maximum(-Q,np.max(lo[None,:]-L*D,axis=1))
 upper=np.minimum(Q,np.min(hi[None,:]+L*D,axis=1))
 return lower,upper,bool(np.all(lower<=upper+1e-12))
def write_csv(name,rows):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
# Full 8-dimensional controlled-phase circuits.
H=np.array([[1,1],[1,-1]])/np.sqrt(2);Ha=np.kron(H,np.eye(4));Z=np.diag([1.,-1.]);Za=np.kron(Z,np.eye(4))
A=np.kron(Z,np.eye(2));B=-np.kron(np.eye(2),Z)
def circuit_mean(t,e,typ):
 O=A if typ==0 else B
 C=np.block([[np.eye(4),np.zeros((4,4))],[np.zeros((4,4)),O]]).astype(complex)
 phase=np.ones(8,dtype=complex)
 for a in range(2):
  for q1 in range(2):
   for q2 in range(2):
    phase[4*a+2*q1+q2]=np.exp(1j*e*a*(q1 if typ==0 else q2))
 psi=np.kron([1.,0.],[0.,np.sin(t),np.cos(t),0.])
 v=Ha@(phase*(C@(Ha@psi)))
 return float(np.real(np.vdot(v,Za@v)))
err=0
for t in np.linspace(0,np.pi/2,17):
 for e in np.linspace(-np.pi/4,np.pi/4,31):
  nuA=np.sin(t)**2-np.cos(t)**2*np.cos(e)
  nuB=-np.cos(t)**2+np.sin(t)**2*np.cos(e)
  err=max(err,abs(circuit_mean(t,e,0)-nuA),abs(circuit_mean(t,e,1)-nuB))
assert err<2e-15
# Phase-probe: system target fixed to |1>; cancel ideal pi by ancilla Z, then measure Y.
Y=np.array([[0,-1j],[1j,0]]);probe_err=0
for e in np.linspace(-Q,Q,101):
 v=np.diag([1.,-1.])@np.diag([1.,-np.exp(1j*e)])@np.array([1.,1.])/np.sqrt(2)
 probe_err=max(probe_err,abs(np.real(np.vdot(v,Y@v))-np.sin(e)))
assert probe_err<1e-14
x=np.tile(np.linspace(0,1,21),2);typ=np.repeat([0,1],21);tau=2/3
Dfull=abs(x[:,None]-x[None,:])+tau*(typ[:,None]!=typ[None,:])
anchors=np.array([0,10,20,21,31,41]);D=Dfull[:,anchors];n=200000
rad=np.sqrt(2*np.log(2*len(anchors)/delta)/n)
eps=.02+.03*x+.02*typ;t=.3;mu=-np.cos(2*t)
coeff=np.where(typ==0,np.cos(t)**2,np.sin(t)**2)
actual=coeff*(1-np.cos(eps));means=np.array([circuit_mean(t,e,int(r)) for e,r in zip(eps,typ)])
assert np.allclose(abs(means-mu),actual,atol=1e-14)
rows=[]
# Paired ratio comparisons use identical anchor samples within each replication.
for rep in range(reps):
 shat=2*rng.binomial(n,(1+np.sin(eps[anchors]))/2)/n-1;lo,hi=intervals(shat,rad)
 for ratio in ratios:
  lower,upper,ok=envelope(lo,hi,D,.03*ratio);T=np.maximum(abs(lower),abs(upper));bounds=coeff*(1-np.cos(T))
  rows.append(dict(study='branch',scenario='smooth',ratio=ratio,rep=rep,compatible=int(ok),angle_covered=int(ok and np.all((eps>=lower)&(eps<=upper))),bias_covered=int(ok and np.all(actual<=bounds+1e-12)),max_bound=float(bounds.max()) if ok else '',nearest_max_bound='',max_actual_bias=float(actual.max()),audit_reject='',shots=len(anchors)*n))
# All-anchor vs prior-clipped nearest-anchor comparison for the 180-context surrogate.
x=np.linspace(0,1,180);anchors=np.arange(0,180,9);hold=np.setdiff1d(np.arange(180),anchors)
D=abs(x[:,None]-x[anchors][None,:]);nearest=np.argmin(D,axis=1);n=4000
ra=np.sqrt(2*np.log(4*len(anchors)/delta)/n);rh=np.sqrt(2*np.log(4*len(hold)/delta)/n)
for scenario in ('shared','smooth','jump'):
 theta=np.full(180,.02) if scenario=='shared' else .02+.03*x
 if scenario=='jump':theta[-1]+=.15
 actual=2*np.sin(abs(theta)/2)
 for rep in range(reps):
  shat=2*rng.binomial(n,(1+np.sin(theta[anchors]))/2)/n-1;lo,hi=intervals(shat,ra)
  vhat=2*rng.binomial(n,(1+np.sin(theta[hold]))/2)/n-1
  for ratio in (ratios if scenario=='smooth' else [1.]):
   L=.03*ratio;lower,upper,ok=envelope(lo,hi,D,L);T=np.maximum(abs(lower),abs(upper));bounds=2*np.sin(T/2)
   lowN=np.maximum(-Q,lo[nearest]-L*D[np.arange(180),nearest]);upN=np.minimum(Q,hi[nearest]+L*D[np.arange(180),nearest]);TN=np.maximum(abs(lowN),abs(upN));bn=2*np.sin(TN/2)
   if ok:assert np.all(bounds<=bn+1e-12)
   rejects=(not ok) or bool(np.any(np.maximum(0,abs(vhat)-rh)>np.sin(T[hold])))
   rows.append(dict(study='surrogate',scenario=scenario,ratio=ratio,rep=rep,compatible=int(ok),angle_covered=int(ok and np.all((theta[hold]>=lower[hold])&(theta[hold]<=upper[hold]))),bias_covered=int(ok and np.all(actual[hold]<=bounds[hold]+1e-12)),max_bound=float(bounds[hold].max()) if ok else '',nearest_max_bound=float(bn[hold].max()),max_actual_bias=float(actual[hold].max()),audit_reject=int(rejects),shots=(len(anchors)+len(hold))*n))
write_csv('results.csv',rows)
summ=[]
for study,scenario,ratio in dict.fromkeys((z['study'],z['scenario'],z['ratio']) for z in rows):
 rr=[z for z in rows if (z['study'],z['scenario'],z['ratio'])==(study,scenario,ratio)];bb=[z['max_bound'] for z in rr if z['compatible']]
 nn=[z['nearest_max_bound'] for z in rr if z['nearest_max_bound']!='']
 summ.append(dict(study=study,scenario=scenario,ratio=ratio,repetitions=len(rr),compatible=sum(z['compatible'] for z in rr),angle_success=sum(z['angle_covered'] for z in rr),bias_success=sum(z['bias_covered'] for z in rr),median_max_bound=float(np.median(bb)) if bb else '',median_nearest_max_bound=float(np.median(nn)) if nn else '',max_actual_bias=rr[0]['max_actual_bias'],audit_rejections=sum(z['audit_reject'] for z in rr if z['audit_reject']!=''),shots=rr[0]['shots']))
write_csv('summary.csv',summ)
(OUT/'verification.json').write_text(json.dumps(dict(seed=20261116,branch_matrix_cases=1054,max_branch_matrix_error=err,max_probe_error=probe_err,ratios=ratios,representative_distance=tau,summary=summ),indent=2)+'\n')
# Generated table is included directly by main.tex.
labels={'branch':r'Controlled branch','surrogate':r'180-context response'}
lines=[r'\begin{table}[ht]\centering\small',r'\caption{Sensitivity to declared $L/L_{\rm true}$ for the smooth scenarios (400 repetitions each). Entries are counts of compatible classes and simultaneous angle/bias coverage successes. Incompatible classes yield no certificate and count as no success. Bounds are medians of maximum setting-specific bias caps over compatible repetitions only; ``--'' means none.}',r'\label{tab:sensitivity}',r'\begin{tabular}{llrrrr}\toprule Study & $L/L_{\rm true}$ & Compatible & Angle & Bias & Median bound\\\midrule']
for z in summ:
 if z['scenario']!='smooth':continue
 label=labels[z['study']];bb=z['median_max_bound'];btxt=f'{bb:.6f}' if bb!='' else '--'
 lines.append(f"{label} & {z['ratio']:.3g} & {z['compatible']} & {z['angle_success']} & {z['bias_success']} & {btxt} "+r'\\')
lines.extend([r'\bottomrule\end{tabular}\end{table}'])
(OUT/'sensitivity_table.tex').write_text('\n'.join(lines)+'\n')
lines=[r'\begin{table}[ht]\centering\small',r'\caption{All-anchor versus nearest-anchor envelopes for the 180-context response at declared $L=0.03$ (400 repetitions). Coverage is simultaneous over 160 holdouts; the nearest-anchor comparison uses the same signed anchor intervals and clips to the same angle prior. ``Audit rejects'' counts either interval/model incompatibility or a holdout-envelope violation.}',r'\label{tab:allanchor}',r'\begin{tabular}{lrrrr}\toprule Scenario & Bias successes & Audit rejects & All-anchor bound & Nearest bound\\\midrule']
for z in summ:
 if z['study']=='surrogate' and z['ratio']==1:
  lines.append(f"{z['scenario'].capitalize()} & {z['bias_success']} & {z['audit_rejections']} & {z['median_max_bound']:.4f} & {z['median_nearest_max_bound']:.4f} "+r'\\')
lines.extend([r'\bottomrule\end{tabular}\end{table}'])
(OUT/'comparison_table.tex').write_text('\n'.join(lines)+'\n')
print('Branch matrix error',err,'probe error',probe_err)
for z in summ:print(z)
