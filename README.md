# GPPLO: A Model with Gender Feature Fusion and Progressive Positive Label Optimization for ICD Auto-Coding

## Preparation

Download [RoBERTa-base-PM-M3-Voc-distill-align](https://github.com/facebookresearch/bio-lm/blob/main/README.md).

Download [MIMIC-III Dataset V1.4](https://physionet.org/content/mimiciii/1.4/), and run `preprocess/prepare_mimic3.py` to get `train.pkl`, `dev.pkl` and  `test.pkl`. 

## Run

```
sh scripts/train_mimic3_full.sh
```

```
sh scripts/test_mimic3_full.sh
```


#### Basic Path
| Arg                | Func                                       | Example                                                      |
| ------------------ | ------------------------------------------ | ------------------------------------------------------------ |
| dataset            | specify dataset                            | --dataset mimic3_50                                          |
| name               | specify experiment name                    | --name plm-ca/debug/...                                      |
| model_name_or_path | specify path of downloaded BERT checkpoint | --model_name_or_path models/RoBERTa-base-PM-M3-Voc-distill-align-hf |

#### Enable GPPLO
| Arg                 | Func                         | Example                     |
| ------------------- | ---------------------------- | --------------------------- |
| embed_code_query    | description knowledge        | --embed_code_query          |
| use_shuffle         |                              | --use_shuffle               |
| use_gender          | Enable gender features       | --use_gender                |
| use_positive_loss   | Enable positive label loss   | --use_positive_loss         |
| positive_loss_alpha | Base weight                  | --positive_loss_alpha 0.002 |
| use_rdrop           | enable R-drop regularization | --use_rdrop                 |
| rdrop_alpha         |                              | --rdrop_alpha 10.0          |

