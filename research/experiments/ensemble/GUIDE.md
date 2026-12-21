# Nabra | Sentiment ensemble
Run inside this folder with Python 3.12 on Linux. The frozen base SI2M-Lab/DarijaBERT-mix downloads on first inference. Alternatively set BASE_MODEL to its local folder. selected.pt contains the tuned last block and classification head.

    python -m pip install -r requirements.txt
    python ensemble.py "منتوج زوين بزاف"

To reproduce, run python fit_lr.py then python score.py then python uncertainty.py. Delete both *_bert.npy caches before scoring to recompute transformer probabilities or when changing inputs. The original transformer experiment is documented in README.md and predict.py runs that component alone.

The LR pipeline uses 591 training reviews plus 300 V3 examples. Weighted V4 uses the same real training set plus 1,000 synthetic examples. This experiment evaluates augmentation on real reviews. Both components use real training data, so this is separate from TSTR.

Validation on 127 real reviews selected 60% transformer probability and 40% LR probability from 21 settings by macro F1, breaking ties by neutral recall then accuracy. The same validation split previously selected the transformer epoch. Test results are exploratory because earlier iterations used this test set.

Nabra-ensemble.csv reports proportions. Negative, neutral and positive columns are recalls. Matrices use true rows and predicted columns in that order (IDs 0, 1, 2). comparison.csv pairs predictions by review. The selected blend classified 99/127 correctly versus 94 for LR, with 10/18 neutral hits versus 8 for LR and 13 for DarijaBERT. The paired intervals resample reviews within true classes 10,000 times with fixed models and weights. They exclude retraining and model selection uncertainty.
