import sys
import csv,numpy as np
rows=list(csv.DictReader(open(sys.argv[1] if len(sys.argv)>1 else 'metrics.csv')))
for group in ('shadow','other','all'):
 for method in ('input','V2','V3','V4'):
  s=[x for x in rows if x['method']==method and group in ('all',x['type'])]
  print(group,method,len(s),np.nanmean([[float(x[k]) for k in ['MAE','PSNR','SSIM','darkMAE']] for x in s],0).round(4))
print('median ms',np.median([float(x['ms']) for x in s]))
for a,b,c,d in zip(*[iter([x for x in rows if x['method']!='excluded'])]*4):
 print(a['id'],*[round(float(x['MAE']),1) for x in (a,b,d)])
