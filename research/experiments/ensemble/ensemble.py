import joblib, sys
from features import labels
from bert import predict
a=float(open('weight.txt').read())
texts=sys.argv[1:] or ['منتوج زوين بزاف']
scores=(1-a)*joblib.load('lr.joblib').predict_proba(texts)+a*predict(texts)
for row in scores:
    print(labels[row.argmax()],dict(zip(labels,row.round(4).tolist())))
