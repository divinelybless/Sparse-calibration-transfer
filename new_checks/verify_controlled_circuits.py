"""Exact logical-circuit matrices and conditional finite-shot angle certificates.
Run with Python 3 + NumPy; all generated outputs remain in this directory.
"""
from pathlib import Path
import numpy as np
import csv,json,sys,platform
out=Path(__file__).resolve().parent
I=np.eye(2); Z=np.diag([1.,-1.]); H=np.array([[1,1],[1,-1]])/np.sqrt(2)
A=np.kron(Z,I); B=-np.kron(I,Z); Ha=np.kron(H,np.eye(4)); Za=np.kron(Z,np.eye(4))
P=np.diag([0.,1.,1.,0.]); assert np.allclose(P@A@P,P@B@P)
def ry(u):return np.array([[np.cos(u/2),-np.sin(u/2)],[np.sin(u/2),np.cos(u/2)]])
def mean(t,u,O):
    psi=np.array([0,np.sin(t),np.cos(t),0]); state=np.kron([1.,0.],psi)
    control=np.block([[np.eye(4),np.zeros((4,4))],[np.zeros((4,4)),O]])
    v=np.kron(ry(u),np.eye(4))@Ha@control@Ha@state
    return float(v@Za@v)
err=0.
for t in np.linspace(0,np.pi/2,17):
 for u in np.linspace(-np.pi,np.pi,31):
  for O in (A,B):err=max(err,abs(mean(t,u,O)+np.cos(2*t)*np.cos(u)))
assert err<1e-12
assert abs(mean(np.pi/2,0,A)-1)<1e-12
assert abs(mean(np.pi/2,np.pi,B)+1)<1e-12
# Metric-envelope exactness verified against finite linear programs if SciPy is available.
from scipy.optimize import linprog
rng=np.random.default_rng(161126);lp_error=0.
for trial in range(30):
 x=np.sort(rng.random(8));dist=abs(x[:,None]-x[None,:]); L=.3;Q=1
 truth=.1+.2*x;anchors=np.array([0,3,7]);lo=truth[anchors]-.02;hi=truth[anchors]+.03
 lower=np.maximum(-Q,np.max(lo[None,:]-L*dist[:,anchors],axis=1))
 upper=np.minimum(Q,np.min(hi[None,:]+L*dist[:,anchors],axis=1))
 mat=[];rhs=[]
 for i in range(8):
  for j in range(8):
   row=np.zeros(8);row[i]+=1;row[j]-=1;mat.append(row);rhs.append(L*dist[i,j])
 bounds=[(-Q,Q)]*8
 for k,a in enumerate(anchors):bounds[a]=(lo[k],hi[k])
 for i in range(8):
  c=np.eye(8)[i]
  mn=linprog(c,A_ub=mat,b_ub=rhs,bounds=bounds,method='highs')
  mx=linprog(-c,A_ub=mat,b_ub=rhs,bounds=bounds,method='highs')
  assert mn.success and mx.success
  lp_error=max(lp_error,abs(mn.fun-lower[i]),abs(-mx.fun-upper[i]))
assert lp_error<1e-10
# Three fixed contexts are calibrated; all 42 target means computed exactly.
x=np.linspace(0,1,42);anchors=np.array([0,20,41]);n=200000;delta=.05;L=.03;t=.3
mu=-np.cos(2*t); r=np.sqrt(2*np.log(2*len(anchors)/delta)/n)
rows=[]
for scenario in ('shared','smooth','jump'):
 theta=np.full(42,.02) if scenario=='shared' else .02+.03*x
 if scenario=='jump':theta[40]+=.15
 exact=np.array([mean(t,u,A if k%2==0 else B) for k,u in enumerate(theta)])
 assert np.allclose(exact,mu*np.cos(theta),atol=1e-12)
 for rep in range(400):
  shat=2*rng.binomial(n,(1+np.sin(theta[anchors]))/2)/n-1
  sl=np.maximum(-1/np.sqrt(2),shat-r);su=np.minimum(1/np.sqrt(2),shat+r)
  assert np.all(sl<=su)
  lo=np.arcsin(sl);hi=np.arcsin(su);D=abs(x[:,None]-x[anchors][None,:])
  lower=np.maximum(-np.pi/4,np.max(lo-L*D,axis=1))
  upper=np.minimum(np.pi/4,np.min(hi+L*D,axis=1))
  compatible=bool(np.all(lower<=upper+1e-12));assert compatible
  T=np.maximum(abs(lower),abs(upper));bound=abs(mu)*(1-np.cos(T));bias=abs(exact-mu)
  rows.append(dict(scenario=scenario,rep=rep,angle_covered=int(np.all((theta>=lower)&(theta<=upper))),bias_covered=int(np.all(bias<=bound+1e-12)),max_bound=float(bound.max()),max_bias=float(bias.max()),anchor_shots=len(anchors)*n))
with (out/'circuit_results.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
summary=[]
for scenario in ('shared','smooth','jump'):
 rr=[z for z in rows if z['scenario']==scenario]
 summary.append(dict(scenario=scenario,repetitions=len(rr),angle_covered=sum(z['angle_covered'] for z in rr),bias_covered=sum(z['bias_covered'] for z in rr),median_max_bound=float(np.median([z['max_bound'] for z in rr])),max_actual_bias=rr[0]['max_bias'],anchor_shots=rr[0]['anchor_shots']))
report=dict(matrix_max_abs_error=err,linear_program_max_abs_error=lp_error,linear_program_solves=480,summary=summary,python=sys.version,numpy=np.__version__,platform=platform.platform())
(out/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
