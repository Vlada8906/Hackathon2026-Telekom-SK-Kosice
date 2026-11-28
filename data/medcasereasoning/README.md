---
license: mit
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: val
    path: data/val-*
  - split: test
    path: data/test-*
dataset_info:
  features:
  - name: 'Unnamed: 0'
    dtype: int64
  - name: pmcid
    dtype: string
  - name: title
    dtype: string
  - name: journal
    dtype: string
  - name: article_link
    dtype: string
  - name: publication_date
    dtype: string
  - name: text
    dtype: string
  - name: case_prompt
    dtype: string
  - name: diagnostic_reasoning
    dtype: string
  - name: final_diagnosis
    dtype: string
  splits:
  - name: train
    num_bytes: 184830783
    num_examples: 13092
  - name: val
    num_bytes: 7024858
    num_examples: 500
  - name: test
    num_bytes: 13558590
    num_examples: 897
  download_size: 110462115
  dataset_size: 205414231
---
