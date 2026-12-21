import pandas as pd, joblib
from features import build
def read(name):
    return pd.read_csv(name+'.csv',keep_default_na=False)
if __name__=='__main__':
    train=pd.concat([read('train'),read('Nabra-V4').query("source=='V3'")])
    assert len(train)==891
    lr=build('mixed',4).fit(train.text,train.label_id)
    assert list(lr.classes_)==[0,1,2]
    joblib.dump(lr,'lr.joblib')
