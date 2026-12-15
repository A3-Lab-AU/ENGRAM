# ENGRAM

This repository contains a PyTorch implementation of "ENGRAM: Associative Recall for Prolonged Test-Time Adaptation".


## Overview
ENGRAM is a plug-in associative memory for test-time adaptation (TTA) methods such as TENT, ETA/EATA, SAR, ROID and visual prompt tuning. For each test batch, a unit-norm style key `k` (source-standardised VGG-19 log-variances) reads a combination of shared parameter-adjustment directions, and the host starts from `phi_src + U M k + delta`. The host then runs its own unchanged update, a delta-rule write stores the completed adaptation in `M`, and the working residual `delta` is recomputed so that the adapted parameters are preserved exactly. Directions are appended to the orthonormal basis `U` up to a rank cap. There are no domain labels, no per-domain parameter or optimizer copies, no memory decay and no additional loss.

The memory, the style key and the plug-in are implemented in `methods/engram.py`.

## Prerequisites
To use the repository please use the following conda environment

```
conda update conda
conda env create -f environment.yml
conda activate reservoirtta 
```

## Run
To execute the code, use the following command:

```
python test_time.py --cfg <config_filename>
```

Replace `<config_filename>` with the appropriate configuration file located in the `cfgs` directory. ENGRAM uses the `<host>_engram.yaml` config next to the config of the host, e.g. on CIFAR100-C:

- **EATA+ENGRAM** (CSC):
  ```
  python test_time.py --cfg cfgs/cifar100_c/Standard/eata_engram.yaml
  ```
- **EATA+ENGRAM** (CDC):
  ```
  python test_time.py --cfg cfgs/cifar100_c/Standard/eata_engram.yaml SETTING continual_cdc
  ```

The available configs are `tent_engram.yaml`, `eta_engram.yaml` and `eata_engram.yaml` (EATA without and with Fisher regularization), `sar_engram.yaml`, `roid_engram.yaml` (ROID without consistency loss and prior correction) and, for ViT-B/16, `prompt_engram.yaml` (visual prompt tuning). They are provided for CIFAR10-C (WideResNet-28), CIFAR100-C (ResNeXt-29) and ImageNet-C (ResNet-50), and for the additional ImageNet-C backbones (`resnet50_gn`, `vit_b_16`) and CCC. Another method can be wrapped in the same way by adding `class <Method>_ENGRAM(Engram, <Method>)` to `methods/engram.py`.

The first run for a dataset and batch size estimates the source statistics of the style key (1,000 batch descriptors from 2,000 source images) and caches them in `CKPT_DIR/engram`. Later runs reuse this calibration.

## Reproducing the recurring benchmarks
The benchmark uses 15 corruptions at severity 5, 20 recurrences and five seeds. For a given seed, the host, its ReservoirTTA variant and its ENGRAM variant are evaluated on the same stream:

```
for seed in 0 1 2 3 4; do
  for setting in continual continual_cdc; do
    for host in tent eta sar eata roid; do
      for variant in "" _reservoir _engram; do
        python test_time.py --cfg cfgs/cifar100_c/Standard/${host}${variant}.yaml RNG_SEED $seed SETTING $setting
      done
    done
  done
done
```

Replace `cfgs/cifar100_c/Standard` with `cfgs/cifar10_c/Standard` or `cfgs/imagenet_c/resnet50` for the other benchmarks.

Each run saves `results_r=<r>.pkl` and `metrics.json`, which contains for every recurrence the error, the error on the first batch of each visit (re-entry) and over the whole visit, both averaged over the visits, the rank of the memory, and the number of correct predictions of every batch. A visit is a run of consecutive batches from the same domain, so in the CSC setting every corruption is one visit per recurrence and the visit-average error equals the error. In the CDC setting, a batch that contains two domains is assigned to the larger one. To aggregate the seeds of an experiment:

```
python summarize.py output/cifar100_c/Hendrycks2020AugMix_ResNeXt/eata_engram/continual_delta=0.0_bs=200
```

Results are stored in `SAVE_DIR/<dataset>/<arch>/<config name>/<setting>_delta=<delta>_bs=<batch size>/seed=<seed>`, and a run whose results already exist is skipped. Use another `SAVE_DIR` when changing further options of a config, such as the ENGRAM parameters below.

Further protocols of the paper:
- **Diagnostics** (CSC with batch size 64 and 50 batches per corruption): `cfgs/cifar100_c/diagnostic/{eata,eata_reservoir,eata_engram}.yaml`. Add `CORRUPTION.RECUR 100` for the long-horizon stream. The CDC stream of the diagnostics is not provided.
- **ViT-B/16**: `cfgs/imagenet_c/vit_b_16`, where `prompt.yaml` is the host of `prompt_engram.yaml`. The ReservoirTTA rows of the paper use a pool of up to 64 models (`RESERVOIRTTA.MAX_NUM_MODELS 64`). SAR always uses a learning rate of 1e-3 for transformers (`methods/sar.py`), irrespective of `OPTIM.LR`.
- **Transfer to unseen corruptions** (adapt on five corruptions, then evaluate the other ten from the memory read alone): `cfgs/imagenet_c/vit_b_16/eata_engram_transfer.yaml`.
- **Gradual severity**: add `CORRUPTION.SEVERITY "[1, 2, 3, 4, 5, 4, 3, 2, 1]" SAVE_DIR ./output_gradual`.
- **DomainNet-126** (EATA host, the three other domains recur): `cfgs/domainnet126/<source>_{source,eata,eata_reservoir,eata_engram}.yaml` with `<source>` in `real`, `clipart`, `painting`, `sketch`. The images are expected in `DATA_DIR/DomainNet-126` and the source checkpoints in `ckpt/domainnet126/best_<source>_2020.pth`, as in https://github.com/mariodoebler/test-time-adaptation.

The segmentation experiments (Cityscapes-to-ACDC), PACS and the RoTTA host are not part of this repository.

## Parameters to Tune
The default configurations are defined in `conf.py`. Below is a detailed explanation of the key parameters you can adjust:

### General Parameters
- **`DATA_DIR`**: Specifies the path to the data directory where datasets are stored.
- **`SETTING`**: Defines the Test-Time Adaptation (TTA) protocol. Options include:
  - `"continual"`: For the Continual Shifting Corruption (CSC) setting.
  - `"continual_cdc"`: For the Continual Domain Corruption (CDC) setting.
- **`CORRUPTION.RECUR`**: Indicates the number of recurrences for the corruption.

### ENGRAM-Specific Parameters
- **`ENGRAM.BETA`**: The write rate, i.e. the fraction of the coefficient error written per batch (default `0.1`).
- **`ENGRAM.RANK_MAX`**: The maximum number of shared directions (default `64`).
- **`ENGRAM.GROWTH_THR`**: The magnitude of the smoothed out-of-basis adjustment, relative to the completed adjustment, required to append a direction (default `0.25`).
- **`ENGRAM.GROWTH_EMA`**: The smoothing factor of the out-of-basis adjustment (default `0.9`).
- **`ENGRAM.GROWTH_MIN`**: The minimum number of batches between two appended directions (default `10`).
- **`ENGRAM.CARRY`**: The residual carry-over. `full` is the method; `gate` (similarity gating) and `none` are ablations.
- **`ENGRAM.HELDOUT`**: Domains that are evaluated after the stream without host updates, memory writes or growth.


## Thanks
The code base builds upon the implementation of [ReservoirTTA](https://github.com/LTS5/ReservoirTTA), which is derived from https://github.com/mariodoebler/test-time-adaptation. Please follow the latter repository to download datasets under `data` for CIFAR10-C, CIFAR100-C, ImageNet-C, and CCC.

