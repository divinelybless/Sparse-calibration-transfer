"""Regenerate numerical data and table values without altering archived CSVs."""
from pathlib import Path
import subprocess,sys,csv,json,hashlib,platform
import numpy as np, scipy
root=Path(__file__).resolve().parent
for script in ('rerun_sparse_anchor/experiment_sparse_anchor.py','rerun_coherent_composition/experiment_coherent_composition.py','new_checks/verify_controlled_circuits.py','context_studies/experiment_context_envelopes.py','representative_transfer/compare_allocations.py','representative_transfer/compare_signed_transfer.py','representative_transfer/review_baselines.py'):
 subprocess.run([sys.executable,str(root/script)],check=True)
comparisons=[]
for prefix,folder in [('sparse_anchor','rerun_sparse_anchor'),('coherent_composition','rerun_coherent_composition')]:
 for kind in ('results','summary'):
  source=root/f'{prefix}_{kind}.csv'; rerun=root/folder/f'{kind}.csv'
  with source.open() as f:a=list(csv.DictReader(f))
  with rerun.open() as f:b=list(csv.DictReader(f))
  assert a==b,(source,rerun)
  comparisons.append(dict(file=source.name,rows=len(a),row_value_match=True,archived_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),rerun_sha256=hashlib.sha256(rerun.read_bytes()).hexdigest()))
report=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),comparisons=comparisons)
(root/'REPRODUCTION_CURRENT.json').write_text(json.dumps(report,indent=2)+'\n')
# Historical table-value record; current context tables are generated directly by context_studies/experiment_context_envelopes.py.
lines=['% Automatically generated numerical table values; counts are simultaneous setting-specific successes.']
v=json.loads((root/'new_checks/verification.json').read_text())
lines.append('% Table 1: scenario, angle successes, bias successes, median max bound, max bias')
for z in v['summary']:
 lines.append(f"{z['scenario']} & {z['angle_covered']} & {z['bias_covered']} & {z['median_max_bound']:.6f} & {z['max_actual_bias']:.6f} "+r'\\')
for idx,prefix in [(2,'sparse_anchor'),(3,'coherent_composition')]:
 lines.append(f'% Table {idx}: values from archived summary (validated against rerun)')
 with (root/f'{prefix}_summary.csv').open() as f:
  for z in csv.DictReader(f):lines.append('% '+json.dumps(z))
(root/'ARCHIVAL_TABLE_VALUES.tex').write_text('\n'.join(lines)+'\n')
print('All 2406 archived trial/summary rows match reruns; archival and current circuit/envelope checks passed.')
