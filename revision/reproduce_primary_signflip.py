from pathlib import Path
import csv,json
import numpy as np
B=Path(__file__).resolve().parent
rows=list(csv.DictReader((B/'data/Primary_Participant_Inputs.csv').open()))
ref=list(csv.DictReader((B/'data/Primary_Signflip_1000000.csv').open()))
out=[]
for r in ref:
 ds=[np.array([float(x['value']) for x in sorted(rows,key=lambda x:(x['dataset'],x['subject'])) if x['effect']==r['effect'] and x['dataset']==d]) for d in ['uci_har','wisdm_watch_accel']]
 assert [len(x) for x in ds]==[30,50]
 observed=abs(float(np.mean([x.mean() for x in ds])))
 rng=np.random.default_rng(int(r['statistical_seed']));extreme=0
 for done in range(0,1000000,10000):
  signs=rng.choice((-1.,1.),size=(10000,80))
  stats=.5*((signs[:,:30]*ds[0]).mean(1)+(signs[:,30:]*ds[1]).mean(1))
  extreme+=int((np.abs(stats)>=observed-1e-15).sum())
 assert extreme==int(r['extreme_random_draws'])
 out.append({'effect':r['effect'],'raw_p':(extreme+1)/1000001})
p=np.array([x['raw_p'] for x in out]);order=np.argsort(p,kind='stable');adjusted=np.empty(4);last=0.
for rank,i in enumerate(order):
 last=max(last,(4-rank)*p[i]);adjusted[i]=min(1.,last)
for r,a,rr in zip(out,adjusted,ref):
 r['holm_p']=float(a);assert abs(a-float(rr['holm_p']))<1e-15
print(json.dumps({'verified':True,'draws':1000000,'results':out},indent=2))
