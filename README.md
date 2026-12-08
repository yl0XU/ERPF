# ERPF

## Dataset
The dataset used in this project can be downloaded from Baidu Netdisk.

- **Baidu Netdisk Link:**  
  `https://pan.baidu.com/s/1JnrSko_9-ROrc4efFQwE2Q?pwd=y7ec`
- **Extraction Code:**  
  `y7ec`

After downloading and extracting, place the dataset in the following directory: `datasets/`

---

## Pre-trained Model
Pre-trained model weights are available through Baidu Netdisk.

- **Baidu Netdisk Link:**  
  `https://pan.baidu.com/s/1Q8yjuCnMGOkxgd6uYmMQRw?pwd=wyg6`
- **Extraction Code:**  
  `wyg6`

After downloading, place the weights in: `checkpoints/pretrain/`

---

## Trained Model
The trained model weights can also be downloaded from Baidu Netdisk.

- **Baidu Netdisk Link:**  
  `https://pan.baidu.com/s/1PfrP1D_jgIXCOeHZOEx_JA?pwd=7xmi`
- **Extraction Code:**  
  `7xmi`

After downloading, place the weights in: `checkpoints/`

---

## Performance comparison on the three datasets

Table 6 in the manuscript reports the relation-prediction performance of ERPF and
five baselines on three datasets. Each dataset has its own configuration:

| Dataset | Config |
|---|---|
| AID-mini | `configs/e2e_relation_R_50_FPN_AID_mini.yaml` |
| STAR-mini | `configs/e2e_relation_R_50_FPN_STAR_mini.yaml` |
| MARID | `configs/e2e_relation_R_50_FPN_MARID.yaml` |

Evaluate a trained model with

    CUDA_VISIBLE_DEVICES=0 python tools/relation_test_net.py \
      --config-file "configs/e2e_relation_R_50_FPN_MARID.yaml" \
      TEST.IMS_PER_BATCH 1

which prints Recall@50, Recall@100, Accuracy and mRecall@100.

### Dataset splits

The train, validation and test partitions are prepared under `split/`. The two
scripts `create_imdb.sh` and `create_roidb.sh` wrap `vg_to_imdb.py` and
`vg_to_roidb.py` to convert the dataset annotations into `imdb_1024.h5` and
`VG-SGG.h5` / `VG-SGG-dicts.json`, the files consumed by the Visual Genome loader.
Run them once per dataset before training or evaluation.
