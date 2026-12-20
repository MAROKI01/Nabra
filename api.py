import os, re, unicodedata
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoTokenizer

torch.set_num_threads(4)
base = os.getenv('BASE_MODEL','SI2M-Lab/DarijaBERT-mix')
tokenizer = AutoTokenizer.from_pretrained(base)
encoder = AutoModel.from_pretrained(base)
state = torch.load('results/best-delta.pt',map_location='cpu',weights_only=True)
encoder.encoder.layer[-2:].load_state_dict(state['encoder_last_two'])
head = torch.nn.Linear(768,3)
head.load_state_dict(state['head'])
labels = state['labels']
encoder.eval()
head.eval()
app = FastAPI()

def clean(text):
    text = unicodedata.normalize('NFKC',text).lower().replace('ـ','')
    text = text.replace(r'\r\n',' ').replace(r'\n',' ')
    return ' '.join(re.sub(r'https?://\S+|www\.\S+', ' ',text).split())

@torch.inference_mode()
def classify(texts):
    tokens = tokenizer(texts,padding=True,truncation=True,max_length=128,return_tensors='pt')
    mask = tokens.attention_mask.unsqueeze(-1)
    hidden = encoder(**tokens).last_hidden_state
    return head((hidden*mask).sum(1)/mask.sum(1)).softmax(-1)

class Review(BaseModel):
    text: str = Field(min_length=1,max_length=2000)

@app.post('/predict')
def predict(review: Review):
    text = clean(review.text)
    if not text:
        raise HTTPException(422,'Enter a review containing more than links or whitespace.')
    values = classify([text])[0]
    return dict(sentiment=labels[values.argmax().item()],scores=dict(zip(labels,values.tolist())))

from fastapi.staticfiles import StaticFiles
app.mount('/',StaticFiles(directory='web/dist',html=True),name='web')
