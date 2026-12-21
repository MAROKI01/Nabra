import numpy as np, pandas as pd
d=pd.read_csv('comparison.csv')
y=d.label_id.to_numpy()
rng=np.random.default_rng(42)
idx=np.hstack([rng.choice(g,(10000,len(g))) for g in (np.where(y==i)[0] for i in range(3))])
def stats(p):
    t=y[idx]
    q=p[idx]
    f=np.mean([2*((q==i)&(t==i)).sum(1)/((q==i).sum(1)+(t==i).sum(1)) for i in range(3)],axis=0)
    return np.column_stack([(q==t).mean(1),f])
diff=100*(stats(d.Selected.values)-stats(d['LR V3'].values))
print('Selected minus LR, percentage points, paired stratified bootstrap')
print(pd.DataFrame(np.percentile(diff,[2.5,97.5],axis=0),columns=['accuracy','macro F1'],index=['lower','upper']))
