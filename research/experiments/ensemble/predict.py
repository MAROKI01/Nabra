from pathlib import Path
import os,sys,torch
from transformers import AutoTokenizer,AutoModel
from encode import sources
torch.set_num_threads(1)
name=Path('selected.txt').read_text().strip().split('_')[0]
base=os.getenv('BASE_MODEL',sources[name])
tok=AutoTokenizer.from_pretrained(base,do_lower_case=False)
net=AutoModel.from_pretrained(base)
head=torch.nn.Linear(768,3)
state=torch.load('selected.pt',map_location='cpu',weights_only=True)
net.encoder.layer[-1].load_state_dict(state['block'])
head.load_state_dict(state['head'])
net.eval()
@torch.no_grad()
def predict(texts):
    x=tok(texts,padding=True,truncation=True,max_length=96,return_tensors='pt')
    mask=x.attention_mask.unsqueeze(-1)
    h=net(**x).last_hidden_state
    return head((h*mask).sum(1)/mask.sum(1)).argmax(1).tolist()
if __name__=='__main__':
    for result in predict(sys.argv[1:] or ['منتوج زوين بزاف']):
        print(['negative','neutral','positive'][result])
