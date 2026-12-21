import csv,io,os,subprocess,zipfile
from functools import lru_cache
from pathlib import Path
from threading import Lock
import logging
from .inference import ROOT, load_predictor
import numpy as np
from fastapi import FastAPI,UploadFile,HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from .features import clean,labels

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
    return [dict(text=t,sentiment=labels[p.argmax()],scores=dict(zip(labels,p.tolist()))) for t,p in zip(texts,probabilities(texts))]

@app.get('/health')
def health():
    return {'status':'ready','model':predictor.mode,'version':predictor.version,'weights':predictor.weights}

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

# Speech model files are provisioned separately and opened from local storage only.
_whisper_lock = Lock()
_logger = logging.getLogger(__name__)

@lru_cache(maxsize=1)
def whisper():
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
    model_path = Path(os.getenv('WHISPER_MODEL', ROOT.parent / '.models' / 'whisper-tiny'))
    if not model_path.is_dir():
        raise FileNotFoundError('Local Whisper model directory is missing')
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_path, local_files_only=True, use_safetensors=True
    )
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model.eval()
    return pipeline(
        'automatic-speech-recognition', model=model, tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor, device=-1
    )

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
        with _whisper_lock:
            result = whisper()(samples, generate_kwargs={'language':'ar','task':'transcribe'})
        return {'text':result['text'].strip()}
    except Exception:
        _logger.exception('Offline speech transcription failed')
        raise HTTPException(503,'Whisper unavailable. Check the local model directory and dependencies.')

app.mount('/',StaticFiles(directory=ROOT / 'frontend' / 'dist',html=True),name='web')
