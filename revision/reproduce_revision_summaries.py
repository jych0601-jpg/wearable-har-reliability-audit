from pathlib import Path
import csv,json,statistics,collections,re,math
import numpy as np
B=Path(__file__).resolve().parent
S=B/'data'
verified=[]
def read(n):return list(csv.DictReader((S/n).open(encoding='utf-8-sig')))
def write(n,rows):
 reference=read(n)
 assert len(rows)==len(reference),(n,len(rows),len(reference))
 for a,b in zip(rows,reference):
  for k,v in a.items():
   try:assert abs(float(v)-float(b[k]))<1e-12,(n,k,v,b[k])
   except ValueError:assert str(v)==str(b[k]),(n,k,v,b[k])
 verified.append({'file':n,'rows':len(rows),'verified':True})
metrics=list(csv.DictReader((S/'participant_metrics.csv').open()))
modelnames={'LR':'logistic','RF':'random_forest','ET':'extra_trees','HGB':'hist_gradient_boosting','CNN':'cnn1d'}
dsnames={'UCI HAR':'uci_har','WISDM':'wisdm_watch_accel','Equal-dataset mean':'equal_dataset'}

# Model-specific outcomes are reconstructed with the exact stated seed/person weights.
groups=collections.defaultdict(list)
for r in metrics:
 if r['protocol']!='subject_disjoint' or r['method'] not in ['raw','temp']:continue
 groups[tuple(r[k] for k in ['dataset','subject','model','method'])].append(r)
out=[]
for tier in ['original','expanded']:
 paired=collections.defaultdict(dict)
 for (ds,sub,m,method),rows in groups.items():
  rows=[r for r in rows if tier=='expanded' or (r['seed']=='20260911' and m!='cnn1d')]
  if rows:paired[ds,sub,m][method]={k:statistics.mean(float(r[k]) for r in rows) for k in ['brier','nll']}
 g=collections.defaultdict(list)
 for (ds,sub,m),v in paired.items():
  assert set(v)=={'raw','temp'}
  g[ds,m].append({k:v['temp'][k]-v['raw'][k] for k in ['brier','nll']})
 for (ds,m),vals in sorted(g.items()):out.append({'tier':tier,'dataset':ds,'model':m,'delta_brier':statistics.mean(x['brier'] for x in vals),'delta_nll':statistics.mean(x['nll'] for x in vals),'participants':len(vals)})
write('Model_TS_Changes_Verified.csv',out)

# Floor summaries: equal means over dataset/protocol/model cells, raw and TS only.
floor=read('nll_expanded_sensitivity_summary.csv');fr=[]
for eps in [1e-15,1e-12,1e-9,1e-6]:
 row={'floor':eps}
 for method in ['raw','temp']:
  rs=[r for r in floor if r['sensitivity']=='evaluation_floor' and float(r['evaluation_floor'])==eps and r['method']==method]
  assert len(rs)==20
  row[method+'_delta_nll']=statistics.mean(float(r['mean_delta_nll']) for r in rs)
 rs=[r for r in floor if r['sensitivity']=='temperature_refit_input_floor' and float(r['input_floor'])==eps and r['method']=='temp_refit']
 assert len(rs)==20
 row['input_refitted_temp_delta_nll']=statistics.mean(float(r['mean_delta_nll']) for r in rs)
 fr.append(row)
write('NLL_Floor_Aggregates_Verified.csv',fr)

sel=read('selective_80_summary_recovered.csv');sv=[]
for r in sel:
 rs=[x for x in metrics if x['dataset']==r['dataset'] and x['protocol']==r['protocol'] and x['model']==r['model'] and x['seed']=='20260911' and x['method']=='raw']
 full=statistics.mean(float(x['error']) for x in rs)
 sv.append({'dataset':r['dataset'],'protocol':r['protocol'],'model':r['model'],'mean_retention':float(r['achieved_coverage_mean']),'minimum_retention':float(r['achieved_coverage_min']),'full_error':full,'retained_error':float(r['selective_error_mean']),'delta_error':float(r['selective_error_mean'])-full})
write('Deferral_Aggregates_Verified.csv',sv)

hs=read('hgb_three_way_fold_contrasts.csv');hg=[]
for ds in ['uci_har','wisdm_watch_accel']:
 for method in ['raw','temp']:
  for contrast in sorted(set(r['contrast'] for r in hs)):
   rs=[r for r in hs if r['dataset']==ds and r['calibration']==('temperature_scaled' if method=='temp' else method) and r['contrast']==contrast];assert len(rs)==5
   hg.append({'dataset':ds,'method':method,'contrast':contrast,**{k:statistics.mean(float(r[k]) for r in rs) for k in ['delta_macro_f1','delta_brier','delta_nll']}})
write('HGB_Aggregates_Verified.csv',hg)

tm=read('WISDM_Matched_Count_Metrics.csv');tv=[]
for model in ['logistic','hist_gradient_boosting','random_forest']:
 for gap in [10,30,60]:
  row={'model':model,'gap_seconds':gap}
  for metric in ['macro_f1','brier']:
   now=next(r for r in tm if r['dataset']=='WISDM' and r['protocol']==f'temporal_gap_{gap}s' and r['model']==model)
   base=next(r for r in tm if r['dataset']=='WISDM' and r['protocol']=='temporal_gap_0s' and r['model']==model)
   row['delta_'+metric]=float(now[metric])-float(base[metric])
  tv.append(row)
write('Timing_Aggregates_Verified.csv',tv)

# Derive fold population sizes from independently saved internal training-role counts.
role=json.loads((S/'Role_Metadata.json').read_text(encoding='utf8'));roles=[]
for ds,total in [('uci_har',30),('wisdm_watch_accel',50)]:
 train={}
 for r in role:
  m=re.search(re.escape(ds)+r'__subject_disjoint__f(\d)',r['file'])
  if m and 'n_inner_fit_subjects' in r['fields'] and 'n_inner_validation_subjects' in r['fields']:
   k=int(m[1]);val=r['fields']['n_inner_fit_subjects']+r['fields']['n_inner_validation_subjects']
   if k in train:assert train[k]==val
   train[k]=val
 assert set(train)==set(range(5))
 A=np.zeros((5,5))
 for k in range(5):A[k,k]=1;A[k,(k+1)%5]=1
 tests=np.rint(np.linalg.solve(A,np.array([total-train[k] for k in range(5)]))).astype(int)
 assert int(tests.sum())==total
 for k in range(5):roles.append({'dataset':ds,'fold':k,'training':train[k],'calibration':int(tests[(k+1)%5]),'test':int(tests[k])})
write('Fold_People_Verified.csv',roles)


print(json.dumps({"summaries":verified,"model_training_performed":False},indent=2))
