from pathlib import Path
import csv,collections,json
import numpy as np
B=Path(__file__).resolve().parent
records=list(csv.DictReader(open(B/'data/participant_metrics.csv',encoding='utf8')))
out=[]
for tier in ['original','expanded']:
 paired=collections.defaultdict(dict)
 for r in records:
  if r['protocol'] not in ['sample_mixed','subject_disjoint'] or r['method'] not in ['raw','temp']:continue
  if tier=='original' and (r['model']=='cnn1d' or int(r['seed'])!=20260911):continue
  k=tuple(r[x] for x in ['dataset','subject','model','protocol','seed']);paired[k][r['method']]=float(r['brier'])
 model=collections.defaultdict(list)
 for k,r in paired.items():
  assert set(r)=={'raw','temp'}
  model[k[:-1]].append(r['temp']-r['raw'])
 people=collections.defaultdict(list)
 for (ds,subject,m,prot),v in model.items():people[ds,subject,prot].append(float(np.mean(v)))
 cells=collections.defaultdict(list)
 for (ds,subject,prot),v in sorted(people.items()):cells[ds,prot].append(float(np.mean(v)))
 for (ds,prot),v in sorted(cells.items()):
  values=np.array(v);rng=np.random.default_rng(20261126)
  boot=values[rng.integers(len(values),size=(20000,len(values)))].mean(1);lo,hi=np.quantile(boot,[.025,.975])
  out.append({'tier':tier,'dataset':ds,'protocol':prot,'estimate':float(values.mean()),'ci_low':float(lo),'ci_high':float(hi),'people':len(values)})
reference=list(csv.DictReader(open(B/'data/ts_effects_participant_bootstrap.csv')))
max_error=0
for r in reference:
 x=next(x for x in out if all(x[k]==r[k] for k in ['tier','dataset','protocol']))
 for k in ['estimate','ci_low','ci_high']:max_error=max(max_error,abs(x[k]-float(r[k])))
assert max_error<1e-12,max_error
with open(B/'reproduced_ts.csv','w',newline='',encoding='utf8') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
(B/'reproduction_check.json').write_text(json.dumps({'rows':len(out),'bootstrap_draws':20000,'bootstrap_seed':20261126,'max_abs_difference':max_error,'model_training_performed':False},indent=2))
print(json.dumps({'rows':len(out),'max_abs_difference':max_error}))
