import json,joblib,sys
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score,classification_report,confusion_matrix
from features import build,labels,normalize

dev=pd.concat([pd.read_csv('data/'+s+'.csv',keep_default_na=False) for s in ['train','validation']],ignore_index=True)
test=pd.read_csv('data/test.csv',keep_default_na=False)
raw=pd.read_csv(sys.argv[1])
mac=raw[raw['class'].isin(['dialectal','diatectal']) & raw.type.isin(labels)].copy()
mac['text']=mac.tweets.fillna('').map(normalize)
mac['label_id']=mac.type.map(labels.index)
blocked=set(pd.concat([dev,test]).text.map(normalize))
mac=mac[(mac.groupby('text').type.transform('nunique')==1)&~mac.text.isin(blocked|{''})].drop_duplicates('text')
extra=mac.groupby('type').sample(n=min(150,mac.type.value_counts().min()),random_state=42)
print('extra',len(extra),flush=True)
folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(dev,dev.label_id))
def assess(y,p):
    return f1_score(y,p.argmax(1),average='macro')
def score(p):
    return [assess(dev.label_id.iloc[b],p[b]) for a,b in folds]
def training(frame,k):
    return pd.concat([frame,extra]) if k=='MAC' else frame
runs={}
for kind in ['chars','mixed','normalized','MAC']:
    for c in [0.5,4,20]:
        p=np.zeros((len(dev),3))
        for a,b in folds:
            train=training(dev.iloc[a],kind)
            model=build(kind,c).fit(train.text,train.label_id)
            p[b]=model.predict_proba(dev.text.iloc[b])
        runs[kind,c]=p
        print(kind,c,np.mean(score(p)),flush=True)
choices={((k,),1.):v for k,v in runs.items()}
for a in runs:
    for b in runs:
        if a[0]>=b[0]: continue
        for weight in [.25,.5,.75]:
            choices[(a,b),weight]=runs[a]*weight+runs[b]*(1-weight)
def mean(item):
    return np.mean(score(choices[item]))
single=max([i for i in choices if len(i[0])==1],key=mean)
pair=max([i for i in choices if len(i[0])==2],key=mean)
keys,w=max([single,pair],key=mean)
models=[]
for kind,c in keys:
    train=training(dev,kind)
    models.append(build(kind,c).fit(train.text,train.label_id))
weights=[w,1-w][:len(models)]
joblib.dump((models,weights),'advanced.joblib',compress=3)
probs=sum(w*m.predict_proba(test.text) for w,m in zip(weights,models))
pred=probs.argmax(1)
test['prediction']=[labels[i] for i in pred]
test.to_csv('advanced_predictions.csv',index=False)
report=dict(extra=len(extra),folds={str(k):score(v) for k,v in runs.items()},single=str(single),pair=str(pair),pair_scores=score(choices[pair]),selected=str((keys,weights)),test=classification_report(test.label_id,pred,target_names=labels,output_dict=True),matrix=confusion_matrix(test.label_id,pred).tolist())
print(report['selected'],report['test']['macro avg'])
json.dump(report,open('advanced.json','w'),indent=2)
