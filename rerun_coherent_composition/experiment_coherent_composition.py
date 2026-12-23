"""Phase 33: physical gate-composition surrogate for 180 controlled-interference contexts.
NOT physical implementation of original four-qubit Hadamard circuits.
"""
import csv, math
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
rng=np.random.default_rng(332027)
m=180
phi=np.linspace(0.2,2.7,m)
d=1+np.arange(m)%5
C=200000
trials=400
delta=.05
true_theta=.01
# Calibration circuit: +/-1 output with mean sin(theta)
h=math.sqrt(2*math.log(2/delta)/C)
rows=[]
for mode in ('shared','bounded_context','unmodelled_context'):
    for rep in range(trials):
        plus=rng.binomial(C,(1+math.sin(true_theta))/2)
        s_hat=2*plus/C-1
        # Use |sin theta| confidence radius, theta belongs [-pi/4,pi/4].
        theta_up=math.asin(min(1/math.sqrt(2),abs(s_hat)+h))
        # Assumed independent bounded context residual for physically derived bound
        xi_cert=.003 if mode!='shared' else 0.0
        xi=np.zeros(m)
        if mode=='bounded_context':
            xi=.003*np.sin(2.1*np.arange(m))
        elif mode=='unmodelled_context':
            xi=.003*np.sin(2.1*np.arange(m))
            xi[::13]=.16
            # Auditor is not allowed to assert coverage if xi bound is unjustified.
        ideal=np.cos(phi)
        noisy=np.cos(phi+d*true_theta+xi)
        bias=np.abs(noisy-ideal)
        # exact gate-composition norm transfer, with conservative triangle sum
        radii=np.minimum(2,2*d*np.sin(theta_up/2)+2*np.sin(xi_cert/2))
        rows.append(dict(mode=mode,rep=rep,calibration_shots=C,settings=m,
            maximum_actual_bias=float(bias.max()),maximum_certified_bias=float(radii.max()),
            uniform_coverage=int(np.all(bias<=radii+1e-12)),
            theta_upper=float(theta_up),mean_actual_bias=float(bias.mean())))
with (OUT/'results.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with (OUT/'summary.csv').open('w',newline='') as f:
    names=['mode','repetitions','uniform_coverage_rate','median_maximum_actual_bias','median_maximum_certified_bias','calibration_shots']
    w=csv.DictWriter(f,fieldnames=names);w.writeheader()
    for mode in ('shared','bounded_context','unmodelled_context'):
        t=[r for r in rows if r['mode']==mode]
        record=dict(mode=mode,repetitions=len(t),uniform_coverage_rate=np.mean([r['uniform_coverage'] for r in t]),
          median_maximum_actual_bias=np.median([r['maximum_actual_bias'] for r in t]),
          median_maximum_certified_bias=np.median([r['maximum_certified_bias'] for r in t]),
          calibration_shots=C)
        w.writerow(record);print(record)
