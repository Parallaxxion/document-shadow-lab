import csv
import numpy as np
rows=list(csv.DictReader(open('v6_metrics.csv')))
for group in ('shadow','other'):
    for k in ('edgeResidual','faintError','inkContrast','SSIM','MAE','darkMAE','paperGray','paperSD','ms'):
        a=np.array([float(r[k]) for r in rows if r['type']==group and r['method']!='excluded' and r[k]]).reshape(-1,3)
        if len(a):print(group,k,len(a),a.mean(0).round(4))
