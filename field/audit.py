import csv,numpy as np
rows=list(csv.DictReader(open('metrics.csv')))
D={int(r['id']):{} for r in rows if r['method']!='excluded'}
for r in rows:
 if int(r['id']) in D:D[int(r['id'])][r['method']]=r
for key,ids in [('目录',[9499]),('手写及公式',[9505,9508,9511,9523,9524,9527]),('彩批',[9514,9519,9520,9530,9532]),('阴影',[i for i in D if D[i]['input']['type']=='shadow'])]:
 print(key,len(ids))
 for m in ['input','V2','V3','V4']:
  print(m,np.mean([[float(D[i][m][k]) for k in ['MAE','SSIM','darkMAE']] for i in ids],0).round(4))
for k in ['matches','residual','coverage']:
 print(k,min(float(d['input'][k]) for d in D.values()),max(float(d['input'][k]) for d in D.values()))
