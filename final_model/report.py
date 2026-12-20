import json,shutil
from pathlib import Path
import pandas as pd
from encode import sources
rows=[]
pred=pd.read_csv('test.csv')[['row_id','label_id','writing_style']].copy()
for name in sources:
    for setting in ['Real','V3','V4']:
        key=name+'_'+setting
        r=json.loads(Path(key+'.json').read_text())
        t=r['test']
        pred[key]=t['predictions']
        rows.append(dict(model=key,training_rows=r['n'],epoch=r['best_epoch'],validation_f1=r['validation_f1'],
            test_accuracy=t['accuracy'],test_macro_f1=t['macro avg']['f1-score'],
            negative_recall=t['negative']['recall'],neutral_recall=t['neutral']['recall'],positive_recall=t['positive']['recall']))
scores=pd.DataFrame(rows).sort_values('validation_f1',ascending=False)
print(scores.round(4).to_string(index=False))
scores.to_csv('Nabra-transformers.csv',index=False)
pred.to_csv('predictions.csv',index=False)
chosen=scores.iloc[0].model
Path('selected.txt').write_text(chosen)
shutil.copyfile(chosen+'.pt','selected.pt')
