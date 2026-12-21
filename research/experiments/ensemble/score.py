import numpy as np, joblib, json
from sklearn.metrics import f1_score, confusion_matrix
from fit_lr import read, pd
from pathlib import Path
lr=joblib.load('lr.joblib')
def probabilities(split):
    d=read(split)
    cache=Path(split+'_bert.npy')
    if not cache.exists():
        from bert import predict
        np.save(cache,np.vstack([predict(d.text.iloc[i:i+32].tolist()) for i in range(0,len(d),32)]))
    return d,lr.predict_proba(d.text),np.load(cache)
def evaluate(a):
    p=((1-a)*L+a*B).argmax(1)
    y=d.label_id.values
    cm=confusion_matrix(y,p)
    recalls=cm.diagonal()/cm.sum(1)
    return dict(bert_weight=a,accuracy=(y==p).mean(),macro_f1=f1_score(y,p,average='macro'),
                negative=recalls[0],neutral=recalls[1],positive=recalls[2],matrix=str(cm.tolist())),p
d,L,B=probabilities('validation')
grid=pd.DataFrame([evaluate(i/20)[0] for i in range(21)])
grid.to_csv('validation_grid.csv',index=False)
a=grid.sort_values(['macro_f1','neutral','accuracy'],ascending=False,kind='stable').iloc[0].bert_weight
Path('weight.txt').write_text(str(a))
print(grid.iloc[[0,20,int(round(a*20))]])
d,L,B=probabilities('test')
assert np.array_equal(B.argmax(1),json.load(open('DarijaBERT_V4.json'))['test']['predictions'])
out=d[['row_id','label_id']].copy()
rows=[]
for name,w in [('LR V3',0),('DarijaBERT V4',1),('Equal',.5),('Selected',a)]:
    r,out[name]=evaluate(w)
    rows.append(dict(model=name,**r))
out.to_csv('comparison.csv',index=False)
pd.DataFrame(rows).to_csv('Nabra-ensemble.csv',index=False)
print(Path('Nabra-ensemble.csv').read_text())
