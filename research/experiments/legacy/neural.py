import sys,copy,json
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.linear_model import LogisticRegression
from features import labels

torch.set_num_threads(3)
torch.manual_seed(42)
frames=[pd.read_csv('data/'+s+'.csv',keep_default_na=False) for s in ['train','validation','test']]
y=[torch.tensor(f.label_id.to_numpy()) for f in frames]
def evaluate(i,p):
    report=classification_report(y[i],p,target_names=labels,output_dict=True,zero_division=0)
    report['matrix']=confusion_matrix(y[i],p).tolist()
    return report
def save(name,hist,p):
    report=dict(history=hist,test=evaluate(2,p))
    json.dump(report,open(name+'.json','w'),indent=2)
    print(name,max(hist),report['test']['macro avg'],flush=True)

class Classifier(nn.Module):
    def __init__(self,kind,n):
        super().__init__()
        self.embed=nn.Embedding(n,64,padding_idx=0)
        self.cnn=kind=='TextCNN'
        self.layer=nn.Conv1d(64,96,5,padding=2) if self.cnn else nn.LSTM(64,48,batch_first=True,bidirectional=True)
        self.head=nn.Sequential(nn.Dropout(.3),nn.Linear(96,3))
    def forward(self,x):
        h=self.embed(x)
        if self.cnn:
            h=self.layer(h.transpose(1,2)).transpose(1,2).relu()
        else:
            h=self.layer(h)[0]
        return self.head(h.masked_fill((x==0).unsqueeze(-1),-1e5).amax(1))

def train(name):
    vocab={s:i+2 for i,s in enumerate(sorted(set(''.join(frames[0].text))))}
    x=[torch.tensor([[vocab.get(c,1) for c in s[:128]]+[0]*max(0,128-len(s)) for s in f.text]) for f in frames]
    model=Classifier(name,len(vocab)+2)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    loss=nn.CrossEntropyLoss(weight=1/torch.bincount(y[0]).float())
    hist=[]
    for epoch in range(10):
        model.train()
        for idx in torch.randperm(len(x[0])).split(32):
            opt.zero_grad()
            loss(model(x[0][idx]),y[0][idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            hist.append(evaluate(1,model(x[1]).argmax(1))['macro avg']['f1-score'])
        if hist[-1]==max(hist):
            best=copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    torch.save(dict(weights=best,vocab=vocab),name+'.pt')
    save(name,hist,model(x[2]).argmax(1))

@torch.inference_mode()
def frozen(name,path):
    from transformers import AutoTokenizer,AutoModel
    tok=AutoTokenizer.from_pretrained(path,do_lower_case=False)
    encoder=AutoModel.from_pretrained(path).eval()
    texts=pd.concat(frames).text.tolist()
    rows=[]
    order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
    for start in range(0,len(order),16):
        batch=tok([texts[i] for i in order[start:start+16]],padding=True,truncation=True,max_length=128,return_tensors='pt')
        mask=batch.attention_mask.unsqueeze(-1)
        rows.extend(((encoder(**batch).last_hidden_state*mask).sum(1)/mask.sum(1)).numpy())
    x=np.split(np.array(rows)[np.argsort(order)],[591,718])
    models=[LogisticRegression(C=c,class_weight='balanced',max_iter=2000).fit(x[0],y[0]) for c in [.1,1,10]]
    hist=[evaluate(1,m.predict(x[1]))['macro avg']['f1-score'] for m in models]
    save(name,hist,models[np.argmax(hist)].predict(x[2]))

if __name__=='__main__':
    if len(sys.argv)>1:
        frozen(*sys.argv[1:])
    else:
        for kind in ['TextCNN','BiLSTM']:
            train(kind)
