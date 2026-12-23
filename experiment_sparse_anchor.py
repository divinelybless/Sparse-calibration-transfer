"""Phase32: preregistered anchor/holdout test for an abstract 180-setting context family.
NOT a native execution of Hadamard circuits. Never infers Lipschitz model from heldout data.
"""
import numpy as np, csv
from pathlib import Path
OUT=Path(__file__).resolve().parent
rng=np.random.default_rng(32027)
M=180; anchors=np.arange(0,M,9); hold=np.setdiff1d(np.arange(M),anchors)
x=np.arange(M)/(M-1)
delta=.05; C=4000; V=4000; reps=400
L=.03 # externally postulated upper bound on |theta_i-theta_j|/|x_i-x_j|
# for rotation about Y, bias <= 2 sin(min(pi, |theta|)/2)
rows=[]
for scenario in ['shared','context_drift','unmodelled_jump']:
 for rep in range(reps):
  true_theta=np.full(M,.02)
  if scenario != 'shared': true_theta=.02+.03*x
  if scenario=='unmodelled_jump': true_theta[hold[-1]]+=.15 # violates declared L
  # finite calibration data. Use calibration failure delta/2; holdout audit at delta/2
  shat=2*rng.binomial(C,(1+np.sin(true_theta[anchors]))/2)/C-1
  rad=np.sqrt(2*np.log(4*len(anchors)/delta)/C)
  # requires a priori theta in [-pi/4,pi/4]
  s_hi=np.minimum(np.sin(np.pi/4),np.abs(shat)+rad)
  theta_up=np.arcsin(s_hi)
  nearest=np.argmin(np.abs(x[hold,None]-x[anchors][None,:]),axis=1)
  predicted_theta=theta_up[nearest]+L*np.abs(x[hold]-x[anchors[nearest]])
  predicted_bias=2*np.sin(np.minimum(np.pi,predicted_theta)/2)
  actual_bias=2*np.sin(np.abs(true_theta[hold])/2) # worst case over possible ancilla states
  # independent holdout measurement of sin theta. Directly tests bound for sin(theta), not universal circuit transfer.
  vhat=2*rng.binomial(V,(1+np.sin(true_theta[hold]))/2)/V-1
  audit_rad=np.sqrt(2*np.log(4*len(hold)/delta)/V)
  empirical_lower=np.maximum(0,np.abs(vhat)-audit_rad)
  falsified=bool(np.any(empirical_lower>np.sin(np.minimum(np.pi/2,predicted_theta))))
  rows.append(dict(scenario=scenario,rep=rep,num_settings=M,num_anchors=len(anchors),num_holdout=len(hold),calibration_shots=len(anchors)*C,holdout_shots=len(hold)*V,total_shots=len(anchors)*C+len(hold)*V,max_true_bias=float(actual_bias.max()),max_certified_bias=float(predicted_bias.max()),all_true_bias_covered=bool(np.all(actual_bias<=predicted_bias)),audit_rejects_model=falsified,max_angle_violation=float(np.max(np.abs(true_theta[hold])-predicted_theta))))
with (OUT/'results.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
with (OUT/'summary.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['scenario','repetitions','certified_coverage','holdout_rejection_rate','median_max_bias_bound','median_true_worst_bias','total_shots'])
 for scenario in ['shared','context_drift','unmodelled_jump']:
  rs=[r for r in rows if r['scenario']==scenario]
  w.writerow([scenario,len(rs),np.mean([r['all_true_bias_covered'] for r in rs]),np.mean([r['audit_rejects_model'] for r in rs]),np.median([r['max_certified_bias'] for r in rs]),np.median([r['max_true_bias'] for r in rs]),rs[0]['total_shots']])
print((OUT/'summary.csv').read_text())
