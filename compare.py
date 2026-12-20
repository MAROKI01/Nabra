import json, joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.base import clone

splits = [pd.read_csv(f'data/{s}.csv',keep_default_na=False) for s in ['train','validation','test']]
train, val, test = splits
all_rows = pd.concat(splits)
assert all_rows.row_id.is_unique and all_rows.text.is_unique and len(all_rows)==845
labels = ['negative','neutral','positive']
vectors = joblib.load('data/vectorizers.joblib')
combined = FeatureUnion([('words',vectors['Word TF-IDF']),('chars',vectors['Character TF-IDF'])])
frozen = [np.load(f'data/darijabert_mix_{s}.npy') for s in ['train','validation','test']]
def measure(frame,pred):
    report = classification_report(frame.label_id,pred,target_names=labels,output_dict=True,zero_division=0)
    report['matrix'] = confusion_matrix(frame.label_id,pred).tolist()
    return report

def rank(report):
    return report['macro avg']['f1-score'],report['neutral']['recall']

models = {}
for name, features, classifier in [('NB',vectors['BoW'],MultinomialNB),('LR',combined,LogisticRegression),('SVM',combined,LinearSVC),('Frozen',None,LogisticRegression)]:
    candidates = []
    x = [s.text for s in splits] if features else frozen
    for strength in [0.1,1,10]:
        for weight in ([None] if name=='NB' else [None,'balanced']):
            estimator = classifier(alpha=strength) if name=='NB' else classifier(C=strength,class_weight=weight,random_state=42,max_iter=3000)
            if features:
                estimator = Pipeline([('features',clone(features)),('classifier',estimator)])
            estimator.fit(x[0],train.label_id)
            scores = measure(val,estimator.predict(x[1]))
            candidates.append((scores,estimator,[strength,weight]))
    best,model,params = max(candidates,key=lambda c:rank(c[0]))
    models[name] = (best,model,params,x[2])
    print(name,params,rank(best),flush=True)
    joblib.dump(model,name+'.joblib')
history = json.load(open('results/metrics.json'))
best = history['epochs'][history['best_epoch']-1]['validation']
winner = max({**{k:rank(v[0]) for k,v in models.items()},'Tuned':rank(best)},key=lambda k: rank(best if k=='Tuned' else models[k][0]))
print('Selected',winner,flush=True)
open('selected.txt','w').write(winner)
results = {k:dict(validation=v,params=p,test=measure(test,m.predict(x))) for k,(v,m,p,x) in models.items()}
json.dump(results,open('scores.json','w'),indent=2)
