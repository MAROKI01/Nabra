import re, unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.linear_model import LogisticRegression

labels=['negative','neutral','positive']

def clean(text):
    text=unicodedata.normalize('NFKC',text).lower().replace('ـ','')
    text=text.replace(r'\r\n',' ').replace(r'\n',' ')
    return ' '.join(re.sub(r'https?://\S+|www\.\S+', ' ',text).split())

def normalize(text):
    text=re.sub(r'(.)\1{2,}',r'\1',clean(text))
    return re.sub(r'(?<!\w)(ma\s?\w{2,}ch|ما\s?\w{2,}ش)(?!\w)',r'\1 negation',text)

def build(kind,c):
    prep=normalize if kind=='normalized' else clean
    chars=TfidfVectorizer(analyzer='char',ngram_range=(2,5),preprocessor=prep,sublinear_tf=True,min_df=2)
    words=TfidfVectorizer(ngram_range=(1,2),preprocessor=prep,sublinear_tf=True,token_pattern=r'\w+|[^\w\s]')
    features=chars if kind=='chars' else FeatureUnion([('words',words),('chars',chars)])
    return make_pipeline(features,LogisticRegression(C=c,class_weight='balanced',max_iter=500))
