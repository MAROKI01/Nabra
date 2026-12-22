import csv,io,os,subprocess,zipfile
import logging
from .inference import ROOT, load_predictor
import numpy as np
from fastapi import FastAPI,UploadFile,HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from .features import clean,labels
from .speech import active_speech_model, transcribe_speech
from .preprocessing import contrast_clauses

app=FastAPI(title='Nabra')
predictor=load_predictor()
class Review(BaseModel):
    text:str=Field(min_length=1,max_length=2000)
class Batch(BaseModel):
    reviews:list[str]=Field(min_length=1,max_length=500)

def probabilities(texts):
    return predictor.probabilities(texts)

def analyze(texts):
    if not 1<=len(texts)<=500 or any(len(t)>2000 or not clean(t) for t in texts):
        raise HTTPException(422,'Use 1–500 nonblank reviews of at most 2,000 characters each.')
    results = [dict(text=t,sentiment=labels[p.argmax()],scores=dict(zip(labels,p.tolist()))) for t,p in zip(texts,probabilities(texts))]
    if getattr(predictor, 'preprocessing_enabled', False):
        pairs = [(i, pair) for i, text in enumerate(texts)
                 if (pair := contrast_clauses(text, extended=getattr(predictor, 'retail_rules_enabled', False)))]
        if pairs:
            clauses = [clause for _, pair in pairs for clause in pair]
            predictions = probabilities(clauses).argmax(axis=1)
            for (i, _), first, second in zip(pairs, predictions[::2], predictions[1::2]):
                if {first, second} == {0, 2}:
                    results[i]['mixed_sentiment'] = True
    return results

@app.get('/health')
def health():
    return {'status':'ready','model':predictor.mode,'version':predictor.version,'weights':predictor.weights,'speech_model':active_speech_model()}

@app.post('/predict')
def predict(review:Review):
    return analyze([review.text])[0]

@app.post('/batch')
def batch(data:Batch):
    return analyze(data.reviews)

@app.post('/explain')
def explain(review:Review):
    result=predict(review)
    words=review.text.split()
    candidates=[' '.join(words[:i]+words[i+1:]) for i in range(min(60,len(words)))]
    name=result['sentiment']
    impacts=result['scores'][name]-probabilities(candidates)[:,labels.index(name)]
    return sorted([dict(word=w,change=float(c)) for w,c in zip(words,impacts)],key=lambda t:abs(t['change']),reverse=True)[:6]

@app.post('/import')
def upload(file:UploadFile):
    data=file.file.read(5000001)
    if len(data)>5000000:
        raise HTTPException(413,'Maximum file size is 5 MB.')
    try:
        if file.filename.lower().endswith('.xlsx'):
            import openpyxl
            if sum(f.file_size for f in zipfile.ZipFile(io.BytesIO(data)).infolist())>25000000:
                raise ValueError
            sheet=openpyxl.load_workbook(io.BytesIO(data),read_only=True,data_only=True).active
            rows=sheet.iter_rows(values_only=True,max_col=100)
        else:
            text=data.decode('utf-8-sig')
            rows=csv.reader(io.StringIO(text),delimiter=';' if ';' in text.splitlines()[0] else ',')
        names=[str(x).strip().lower() for x in next(rows)]
        col=next(i for i,v in enumerate(names) if v in ['text','review','comment','avis'])
        reviews=[]
        for row in rows:
            if len(row)>col and row[col] is not None and str(row[col]).strip():
                reviews.append(str(row[col]))
            if len(reviews)>500:
                raise HTTPException(422,'Split files into batches of at most 500 reviews.')
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(422,'Upload a UTF-8 CSV or XLSX with a text or review column.')
    return analyze(reviews)

_logger = logging.getLogger(__name__)

@app.post('/transcribe')
def transcribe(file:UploadFile):
    data=file.file.read(10000001)
    if len(data)>10000000:
        raise HTTPException(413,'Maximum audio size is 10 MB.')
    try:
        audio=subprocess.run(['ffmpeg','-v','error','-protocol_whitelist','pipe','-i','pipe:0','-t','31','-ac','1','-ar','16000','-f','f32le','pipe:1'],input=data,capture_output=True,timeout=15,check=True)
    except FileNotFoundError:
        raise HTTPException(503,'Install FFmpeg to decode audio.')
    except subprocess.SubprocessError:
        raise HTTPException(422,'Unable to decode the audio.')
    samples=np.frombuffer(audio.stdout,dtype=np.float32).copy()
    if samples.size and np.max(np.abs(samples))<0.001:
        raise HTTPException(422,"No audible signal. Choose a clearer clip.")
    if not 0<len(samples)<=480000:
        raise HTTPException(422,'Choose an audio clip up to 30 seconds.')
    try:
        return {'text':transcribe_speech(samples)}
    except Exception:
        _logger.exception('Offline speech transcription failed')
        raise HTTPException(503,'Offline speech model unavailable. Check the local model files.')

app.mount('/',StaticFiles(directory=ROOT / 'frontend' / 'dist',html=True),name='web')
