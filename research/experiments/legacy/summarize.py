import json,io,contextlib
from pathlib import Path
cells=[]
scope={}
def section(title,code):
    cells.append(dict(cell_type='markdown',metadata={},source=title))
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        exec(code,scope)
    cells.append(dict(cell_type='code',metadata={},source=code,execution_count=len(cells)//2+1,outputs=[dict(output_type='stream',name='stdout',text=buf.getvalue())]))
section('# Nabra | Advanced experiments • Noureddine Tahadout\n## 1. Check the data\nUse the project root. This analysis reads the saved runs. Training commands are in README.md.',"""import pandas as pd
import numpy as np
import json
def read(name):
    with open(name+'.json') as f:
        return json.load(f)
parts=[pd.read_csv('data/'+s+'.csv',keep_default_na=False) for s in ['train','validation','test']]
assert pd.concat(parts).row_id.is_unique
print(pd.concat([x.sentiment.value_counts() for x in parts],axis=1,keys=['train','validation','test']))""")
section('## 2. Compare five-fold scores\nThe 718 development reviews are shared by every fold assignment. MAC contributes 150 training examples per class. Run optimize.py to repeat the search.',"""a=read('advanced')
for name,values in {**a['folds'],'Ensemble':a['pair_scores']}.items():
    print(name,round(np.mean(values),4),round(np.std(values,ddof=1),4))
print(a['selected'])""")
section('## 3. Compare experiments\nTextCNN and BiLSTM histories follow epochs 1–10. Frozen encoders use C values 0.1, 1 and 10. The ensemble uses more training examples. The test set is shared and previously inspected.',"""runs=read('scores')
for name in ['TextCNN','BiLSTM','MARBERT','XLMR']:
    runs[name]=read(name)
    print(name,np.round(runs[name]['history'],3))
runs['Ensemble']=a
for name,run in runs.items():
    t=run['test']
    print(name,round(t['accuracy'],4),round(t['macro avg']['f1-score'],4))
    print(np.array(t.get('matrix',run.get('matrix'))))""")
section('## 4. Error analysis by script and label',"""df=pd.read_csv('advanced_predictions.csv',keep_default_na=False)
print(pd.crosstab(df.sentiment,df.prediction))
print(df.assign(correct=df.sentiment==df.prediction).groupby('writing_style').correct.agg(['sum','count','mean']))
print(df.query('prediction != sentiment').head(4)[['text','sentiment','prediction']].to_string(index=False))""")
section('## 5. Inference and local explanation\nPositive change means deleting the word reduced the original class score.',"""from service import predict,explain,Review
sample=Review(text='service zwin walakin livraison khayba')
print(predict(sample))
print(explain(sample))""")
json.dump(dict(nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),cells=cells),open('Nabra.ipynb','w'),ensure_ascii=False)
