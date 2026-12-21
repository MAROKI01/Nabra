import io, time, wave, json
import numpy as np
from openpyxl import Workbook
from fastapi.testclient import TestClient
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.main import app
client=TestClient(app)
assert client.get('/').status_code==200
assert client.get('/health').status_code==200
for bad in ['', '  ', 'https://example.org','a'*2001]:
    assert client.post('/predict',json={'text':bad}).status_code==422
sample=['منتوج زوين بزاف','ma3jebnich','service زوين']
batch=client.post('/batch',json={'reviews':sample}).json()
for row in batch:
    assert client.post('/predict',json={'text':row['text']}).json()['sentiment']==row['sentiment']
    assert client.post('/explain',json={'text':row['text']}).status_code==200
book=Workbook()
book.active.append(['review'])
for s in sample: book.active.append([s])
buf=io.BytesIO()
book.save(buf)
for name,data in [('a.xlsx',buf.getvalue()),('a.csv',('text\n'+'\n'.join(sample)).encode())]:
    assert client.post('/import',files={'file':(name,data)}).json()==batch
assert client.post('/import',files={'file':('a.csv',b'unknown\na')}).status_code==422
assert client.post('/transcribe',files={'file':('bad.wav',b'broken')}).status_code==422
import pandas as pd
times=[]
for row in pd.read_csv(ROOT / 'research/experiments/legacy/advanced_predictions.csv',keep_default_na=False).itertuples():
    start=time.perf_counter()
    assert client.post('/predict',json={'text':row.text}).json()['sentiment']==row.prediction
    times.append(1000*(time.perf_counter()-start))
print('passed',np.percentile(times,[50,95]),batch,flush=True)
buf=io.BytesIO()
with wave.open(buf,'wb') as wav:
    wav.setparams((1,2,16000,0,'NONE','NONE'))
    wav.writeframes(bytes(32000))
response=client.post('/transcribe',files={'file':('silence.wav',buf.getvalue())})
print('audio',response.status_code,response.json())
assert response.status_code==422
