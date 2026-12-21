import torch,sys,copy,json,random
from torch import nn
from transformers import BertConfig,XLMRobertaConfig
from transformers.models.bert.modeling_bert import BertLayer
from transformers.models.xlm_roberta.modeling_xlm_roberta import XLMRobertaLayer
from sklearn.metrics import f1_score,classification_report,confusion_matrix
from encode import frames,sources
import pandas as pd

torch.set_num_threads(1)
train,val,test,syn=frames()
data=pd.concat([train,val,test,syn],ignore_index=True)
y=torch.tensor(data.label_id.values)
names=['negative','neutral','positive']

def fit(name,condition,states,params,config):
    torch.manual_seed(42)
    rng=random.Random(42)
    if name=='XLMR':
        block=XLMRobertaLayer(XLMRobertaConfig(**config))
    else:
        block=BertLayer(BertConfig(**config))
    block.load_state_dict(params)
    head=nn.Linear(768,3)
    opt=torch.optim.AdamW([dict(params=block.parameters(),lr=2e-5),dict(params=head.parameters(),lr=5e-4)],weight_decay=.01)
    ids=list(range(591))
    if condition=='V3':
        ids.extend(845+i for i in syn.index[syn.source=='V3'])
    if condition=='V4':
        ids.extend(range(845,len(states)))
    weights=torch.ones(len(states))
    if condition=='V4':
        weights[845:]=.25
    counts=torch.bincount(y[ids],weights=weights[ids])
    weights*=counts.sum()/(3*counts[y])

    def logits(indices):
        x=nn.utils.rnn.pad_sequence([states[i] for i in indices],batch_first=True)
        mask=torch.arange(x.size(1))[None,:]<torch.tensor([len(states[i]) for i in indices])[:,None]
        output=block(x,attention_mask=(~mask[:,None,None,:]).float()*-1e4)[0]
        return head((output*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True))

    @torch.no_grad()
    def evaluate(start):
        block.eval()
        pred=torch.cat([logits(range(i,min(i+32,start+127))) for i in range(start,start+127,32)]).argmax(1)
        target=y[start:start+127]
        report=classification_report(target,pred,target_names=names,output_dict=True,zero_division=0)
        report['matrix']=confusion_matrix(target,pred).tolist()
        report['predictions']=pred.tolist()
        return report

    history=[]
    best=-1
    for epoch in range(1,4):
        block.train()
        rng.shuffle(ids)
        ids.sort(key=lambda i:len(states[i]))
        batches=[ids[i:i+48] for i in range(0,len(ids),48)]
        rng.shuffle(batches)
        total=0
        for b in batches:
            opt.zero_grad()
            losses=nn.functional.cross_entropy(logits(b),y[b],reduction='none')
            loss=(losses*weights[b]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(block.parameters())+list(head.parameters()),1.)
            opt.step()
            total+=loss.item()*len(b)
        v=evaluate(591)
        score=v['macro avg']['f1-score']
        print(name,condition,epoch,round(score,4),flush=True)
        history.append(dict(epoch=epoch,loss=total/len(ids),validation=v))
        if score>best:
            best=score
            chosen=epoch
            saved=copy.deepcopy(dict(block=block.state_dict(),head=head.state_dict()))
    head.load_state_dict(saved['head'])
    block.load_state_dict(saved['block'])
    key=name+'_'+condition
    torch.save(saved,key+'.pt')
    result=dict(name=name,condition=condition,n=len(ids),best_epoch=chosen,validation_f1=best,history=history,test=evaluate(718))
    with open(key+'.json','w') as file:
        json.dump(result,file,indent=2)

if __name__=='__main__':
    for name in sys.argv[1:] or sources:
        cache=torch.load(name+'.cache',weights_only=False,map_location='cpu')
        for condition in ['Real','V3','V4']:
            fit(name,condition,*cache)
