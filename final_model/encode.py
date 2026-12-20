import sys, torch, pandas as pd
from transformers import AutoModel, AutoTokenizer
from pathlib import Path

sources={'DarijaBERT':'SI2M-Lab/DarijaBERT-mix','MARBERT':'UBC-NLP/MARBERT','XLMR':'FacebookAI/xlm-roberta-base'}
def frames():
    train,val,test,syn=[pd.read_csv(f+'.csv',keep_default_na=False) for f in ['train','validation','test','Nabra-V4']]
    assert [len(f) for f in [train,val,test,syn]]==[591,127,127,1000]
    assert len(set(train.row_id)|set(val.row_id)|set(test.row_id))==845
    assert (syn.source=='V3').sum()==300
    return train,val,test,syn

@torch.no_grad()
def encode(name,path):
    data=pd.concat(frames(),ignore_index=True)
    tok=AutoTokenizer.from_pretrained(path,do_lower_case=False)
    net=AutoModel.from_pretrained(path).eval()
    last=net.encoder.layer[-1]
    net.encoder.layer=net.encoder.layer[:-1]
    net.pooler=None
    encoded=tok(data.text.tolist(),truncation=True,max_length=96)
    seqs=encoded['input_ids']
    order=sorted(range(len(data)),key=lambda i:len(seqs[i]))
    outputs=[None]*len(data)
    for i in range(0,len(order),32):
        batch=order[i:i+32]
        tokens=tok.pad([{'input_ids':seqs[j]} for j in batch],return_tensors='pt')
        states=net(**tokens).last_hidden_state
        for j,row in zip(batch,states):
            outputs[j]=row[:len(seqs[j])].clone()
        if i%320==0: print(name,i,flush=True)
    torch.save((outputs,last.state_dict(),net.config.to_dict()),name+'.cache')
    print(name,'ready',flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    for name,path in zip(sources,sys.argv[1:] or sources.values()):
        if not Path(name+'.cache').exists():
            encode(name,path)
