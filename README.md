# PairSCL - pair-level supervised contrastive learning

> **Archived Code / Known Issues:** This repository is archived as originally released for ICASSP 2022 and is not actively maintained. Known issues found in code review:
> - **MNLI mismatched dev cache collision (`main_validate.py:328`, `util.py:125-133`):** `mismatch_dataset` passes `"validate_match"` instead of `"validate_mismatch"`, so mismatched dev reuses the matched dev cache.
> - **MNLI test bypasses `PairSupConBert` (`main_test.py:114-115`):** `test_mnli()` calls `model.encoder(**inputs)` and feeds raw BERT pooler output to `classifier`, skipping cross-attention, enhancement, projection, and `pooler`.
> - **SNLI test feature export bug (`main_test.py:84`):** `features[1]` indexes a single sample from `[B, H]` instead of storing the full batch (and raises `IndexError` when batch size is 1).
> - **Other reproducibility gaps:** `preprocessing/preprocess_mnli.py:114-132` comments out MNLI test preprocessing; `util.py:137,162` casts string `guid` values to `torch.long`; `.cuda(args.gpu)` is overwritten by `.cuda()` in `main_supcon.py:157`, `main_validate.py:406,455`, and `main_test.py:77,112`; `main_test.py:152` fails if `--gpu` is omitted; `losses.py:66` can produce `NaN` when a class appears only once in a batch; `bert_model.py:90-106` zeroes `[CLS]` in `input_ids2` and passes unsplit `attention_mask`/`token_type_ids`; `bert_model.py:1-2` contains unused `turtle`/`requests` imports; `requirements.txt` is missing.

The source code of paper ["PAIR-LEVEL SUPERVISED CONTRASTIVE LEARNING FOR NATURAL LANGUAGE INFERENCE"](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9746499) at ICASSP 2022.

## Environments
pytorch=1.8.1, transformers=4.2.1

## Fetch the data to train and test the model
```
fetch_data.py [-h] [--dataset_url DATASET_URL]
              [--target_dir TARGET_DIR]
```

## Preprocess the data
```
preprocess_*.py [-h] [--config CONFIG]
```


## Train the encoder
```
python main_supcon.py  --epoch EPOCH --batch_size BatchSize --dataset Dataset --dist-url tcp://localhost:10001 --multiprocessing-distributed --world-size 1 --rank 0 
```

## Train the classifier
```
python main_validate.py --dataset Dataset --ckpt pathToModel --dist-url tcp://localhost:10001 --multiprocessing-distributed --world-size 1 --rank 0
```

## Test the model
```
python main_test.py --dataset Dataset --gpu GPU --ckpt_bert pathToEncoder --ckpt_classifier pathToClassifier
```

# Reference
If the code is used in your research, hope you can cite our paper as follows:
```
@INPROCEEDINGS{9746499,
  author={Li, Shu’ang and Hu, Xuming and Lin, Li and Wen, Lijie},
  booktitle={ICASSP 2022 - 2022 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)}, 
  title={Pair-Level Supervised Contrastive Learning for Natural Language Inference}, 
  year={2022},
  volume={},
  number={},
  pages={8237-8241},
  doi={10.1109/ICASSP43922.2022.9746499}}
  ```
