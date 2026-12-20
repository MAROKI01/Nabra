# Nabra | Nine partial fine-tuning experiments

Run from this extracted folder with Python 3.12 on Linux. Install torch 2.15 CPU, transformers 4.48.3, sentencepiece, numpy, pandas and scikit-learn 1.8.0. Use the pretrained models specified in encode.py or pass three local directories to encode.py in DarijaBERT, MARBERT, XLMR order. This package includes the selected final encoder block and classification head. Inference downloads the corresponding pretrained base on first use. Set BASE_MODEL to its local folder for offline use.

    python predict.py "ma3jebnich" "منتوج زوين بزاف"
    python encode.py
    python train.py
    python report.py

Use a clean directory for a new experiment. The encoder skips existing .cache files. Delete caches before changing data, row order, model versions or tokenization. Keep model files from trusted sources. The three training commands recreate the checkpoints and metrics. Only the winning checkpoint is bundled to keep the archive small.

## Protocol
The original ohidaoui/darija-reviews splits contain 591 training, 127 validation and 127 test examples. V3 adds 300 assistant-authored reviews with base weight 1. V4 includes those same 300 plus 700 new reviews, all with base weight 0.25. The real examples have base weight 1. Class balancing uses inverse weighted class frequencies. The synthetic labels are provisional and have not received independent human validation.

Each backbone encodes up to 96 tokens. The embedding layer and the first eleven transformer blocks are frozen in evaluation mode. Training uses their cached output. For each run the final encoder block starts from its original pretrained parameters, and a new linear layer starts from seed 42. Masked mean pooling includes special tokens. AdamW uses 0.00002 for the last block and 0.0005 for the head. Batch size is 48 with length grouping, dropout in the final block, gradient clipping at 1 and three epochs. With fixed epochs the larger training sets get more optimizer steps. This compares training recipes, and the effects of sample count and update count are intertwined.

The highest validation macro F1 selects the epoch and the overall checkpoint. Each JSON has per-epoch validation reports, selected test metrics, predictions and confusion matrices. Rows are actual labels, columns predicted, ordered negative (0), neutral (1), positive (2). The test set has been reused in earlier Nabra studies. One training seed and 18 neutral test examples limit precision. Use independent merchant feedback for a fresh evaluation. The standalone inference script returns one sentiment per argument.

## Findings
DarijaBERT V4 selected epoch 3 with validation macro F1 0.7305 and test macro F1 0.6695. It classified 89/127 correctly. Compared with its real-only condition it recognized 13 versus 6 neutral cases but detected 27 versus 29 complaints. Weighted V4 had the highest validation and test macro F1 within each backbone. Real-only XLM-R predicted neutral 117 times and never predicted positive. Its failure under these settings limits conclusions about this architecture. Earlier V3 logistic regression scored 0.6733 test macro F1 and 94/127 correct. The small F1 difference is descriptive.
