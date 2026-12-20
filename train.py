"""Fine-tune the last two DarijaBERT-mix layers and a sentiment head."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', default='SI2M-Lab/DarijaBERT-mix')
parser.add_argument('--splits', type=Path, required=True)
parser.add_argument('--output', type=Path, default=Path('results'))
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
torch.manual_seed(42)
torch.set_num_threads(4)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
labels = ['negative','neutral','positive']
frames = [pd.read_csv(args.splits/f'{name}.csv') for name in ('train','validation')]
assert [len(frame) for frame in frames] == [591,127]
assert not set(frames[0].row_id) & set(frames[1].row_id)
tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
encoder = AutoModel.from_pretrained(args.checkpoint).to(device)
encoder.requires_grad_(False)
encoder.encoder.layer[-2:].requires_grad_(True)
head = torch.nn.Linear(encoder.config.hidden_size,len(labels)).to(device)
optimizer = torch.optim.AdamW([
    {'params':encoder.encoder.layer[-2:].parameters(),'lr':2e-5},
    {'params':head.parameters(),'lr':5e-4},
],weight_decay=.01)
counts = frames[0].sentiment.value_counts()
weights = torch.tensor([len(frames[0])/(len(labels)*counts[label]) for label in labels],
                       dtype=torch.float32,device=device)
loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

def loader(frame, shuffle):
    records = list(zip(frame.text,frame.sentiment.map(labels.index)))
    def collate(batch):
        texts, targets = zip(*batch)
        tokens = tokenizer(list(texts),padding=True,truncation=True,max_length=128,return_tensors='pt')
        return tokens.to(device),torch.tensor(targets,device=device)
    return DataLoader(records,batch_size=16,shuffle=shuffle,collate_fn=collate)

def logits(tokens):
    hidden = encoder(**tokens).last_hidden_state
    mask = tokens.attention_mask.unsqueeze(-1)
    return head((hidden*mask).sum(1)/mask.sum(1))

train, validation = (loader(frame,i==0) for i,frame in enumerate(frames))
best = -1.0
history = []
for epoch in range(1,4):
    encoder.eval()
    encoder.encoder.layer[-2:].train()
    head.train()
    total = 0.0
    for tokens,targets in train:
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(logits(tokens),targets)
        loss.backward()
        optimizer.step()
        total += loss.item()
    encoder.eval()
    head.eval()
    gold, predictions = [], []
    with torch.inference_mode():
        for tokens,targets in validation:
            gold.extend(targets.tolist())
            predictions.extend(logits(tokens).argmax(-1).tolist())
    report = classification_report(gold,predictions,labels=range(3),target_names=labels,
                                   output_dict=True,zero_division=0)
    score = report['macro avg']['f1-score']
    history.append({'epoch':epoch,'train_loss':total/len(train),'validation':report,
                    'confusion_matrix':confusion_matrix(gold,predictions,labels=range(3)).tolist()})
    if score > best:
        best = score
        best_epoch = epoch
        torch.save({'encoder_last_two':encoder.encoder.layer[-2:].state_dict(),
                    'head':head.state_dict(),'labels':labels},args.output/'best-delta.pt')
    (args.output/'metrics.json').write_text(json.dumps({
        'best_epoch':best_epoch,'epochs':history,'device':str(device)},indent=2))
    print(f'Epoch {epoch}: loss={total/len(train):.3f}, validation macro-F1={score:.3f}, '
          f'neutral recall={report["neutral"]["recall"]:.3f}',flush=True)
