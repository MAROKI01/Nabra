import json,time
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from fastapi.testclient import TestClient
from api import app,labels,classify,clean

def evaluate(split):
    frame = pd.read_csv('data/'+split+'.csv',keep_default_na=False)
    texts = frame.text.tolist()
    preds = []
    for i in range(0,len(texts),8):
        preds.extend(classify(texts[i:i+8]).argmax(1).tolist())
    scores = classification_report(frame.label_id,preds,target_names=labels,output_dict=True)
    scores['matrix'] = confusion_matrix(frame.label_id,preds).tolist()
    frame['prediction'] = [labels[p] for p in preds]
    print(split,scores['macro avg'],scores['matrix'],flush=True)
    return frame,scores

_,validation = evaluate('validation')
assert abs(validation['macro avg']['f1-score']-json.load(open('results/metrics.json'))['epochs'][1]['validation']['macro avg']['f1-score'])<1e-6
frame,test = evaluate('test')
frame.to_csv('predictions.csv',index=False)
results = json.load(open('scores.json'))
results['Tuned'] = dict(validation=validation,test=test)
json.dump(results,open('scores.json','w'),indent=2)
client = TestClient(app)
for bad in ['', '   ','https://example.com','x'*2001,None]:
    assert client.post('/predict',json={'text':bad}).status_code==422
times = []
for text in ['منتوج زوين بزاف','ma3jebnich','service زوين'] + frame.text.tolist():
    start = time.perf_counter()
    response = client.post('/predict',json={'text':text})
    times.append((time.perf_counter()-start)*1000)
    assert response.status_code==200
    assert response.json()['sentiment']==labels[classify([clean(text)])[0].argmax().item()]
print('Median and p95 ms',np.percentile(times[3:],[50,95]),flush=True)
