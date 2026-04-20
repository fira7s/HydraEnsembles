# Ensembling Pruned Attention Heads for Uncertainty-Aware Efficient Transformers

This codebase provides a Pytorch implementation for the paper [Ensembling Pruned Attention Heads for Uncertainty-Aware Efficient Transformers](https://openreview.net/pdf?id=pJZbMECfLP) at ICLR 2026.

### Abstract

Uncertainty quantification (UQ) is essential for deploying deep neural networks in safety-critical settings. Although methods like Deep Ensembles achieve strong UQ performance, their high computational and memory costs hinder scalability to large models. We introduce Hydra Ensembles, an efficient transformer-based ensemble that prunes attention heads to create diverse members and merges them via a new multi-head attention with grouped fully-connected layers. This yields a compact model with inference speed close to a single network, matching or surpassing Deep Ensembles in UQ performance without retraining from scratch. We also provide an in-depth analysis of pruning, showing that naive approaches can harm calibration, whereas Hydra Ensembles preserves robust uncertainty. Experiments on image and text classification tasks, with various architectures, show consistent gains over Deep Ensembles. Remarkably, in zero-shot classification on ImageNet-1k, our approach surpasses state of the art methods, even without requiring additional training.

### Illustration

![Arch_figure](./images/fig.png)

# Setup

## Environment and Packages
```bash
conda create -n hydra python=3.10
conda activate hydra
pip install -r requirements.txt
```
## CLIP

### Navigate to CLIP Directory

```bash
cd CLIP
```

### Download Data

```bash
python utils/download_data.py
```

**Note**: ImageNet training data must be downloaded manually. Get the ILSVRC2012 train split from https://www.image-net.org/download/

### Get Checkpoints

#### Gradient Pruning (24 Heads)

```bash
python get_pruned_ckpt.py \
  --heads_to_prune 24 \
  --strategy gradient \
  --out_dir checkpoints
```

#### Circuit-Based Pruning

```bash
python get_pruned_ckpt.py \
  --heads_to_prune <number_heads_to_prune> \
  --strategy predefined \
  --out_dir checkpoints \
  --circuit_path circuit/.../circuit.json \
  --prune_text_encoder  # Optional: include if circuit has pruned text encoder
```

**Note**: You can extract circuits yourself using `pruning/circuit_CLIP.py`

### Evaluation

#### Classification and OOD Detection

```bash
python testing/test.py --eval_ood
```

#### Temperature Scaling

Comment out `BayesVLM` in `testing/test.yaml` and run:

```bash
python testing/test.py --eval_temp_scaling
```

#### ViLU Evaluation

```bash
# For classification datasets
python testing/test_vilu.py --dataset_cls [dataset1 dataset2 ...]

# For OOD datasets
python testing/test_vilu.py --dataset_ood dataset_name
```

### ViT-B/16 (Vision Transformer)

- Code is provided to:
  - **Load a 3-member deep ensemble** of ViT-B/16 checkpoints
  - **Structurally prune attention heads** (gradient/Taylor or predefined “circuit” head lists)
  - **Merge the 3 pruned models into a single fused model** (Hydra/GFC) for computational efficiency
  - **Evaluate classification + OOD detection** with Torch-Uncertainty

#### ImageNet-1K


- Deep ensemble vs Hydra (gradient-based pruning):

```bash
python ViT/Imagenet1k/hydra_taylor.py
```

- Deep ensemble vs Hydra (circuit-based):

```bash
python ViT/Imagenet1k/hydra_circuit.py
```

- (Optional) Re-extract circuits (writes `circuits/{acc,ood,avg}.json`):

```bash
python ViT/Imagenet1k/circuits/extract_circuit.py
```

#### CIFAR100

- Deep ensemble vs Hydra (gradient-based pruning):

```bash
python ViT/Cifar100/hydra_taylor.py
```

- Deep ensemble vs Hydra (circuit-based pruning):

```bash
python ViT/Cifar100/hydra_circuit.py
```

- (Optional) Re-extract circuits (writes `circuits/{acc,ood,avg}.json`):

```bash
python ViT/Cifar100/circuits/extract_circuit.py
```

- An example fine-tunning script is provided under `Imagenet1k/`

#### GFC Implementation

For the GFC implementation where multiple members are combined into one single model it can possibly be better optimized using custom kernels, the most speed up we got with current code is up to ~3× times for certain batch sizes.

### BERT-base
- Code is provided to:
  - structurally prune BERT attention heads (magnitude/gradient/circuit)
  - evaluate SST-2 **in-distribution** performance and **OOD** detection using Torch-Uncertainty
  - use extracted circuits from `Bert/circuits/{acc,ood,avg}.json`

#### Example runs (SST-2 + OOD)

- Deep ensemble vs hydra ensemble (gradient/taylor pruning):

```bash
python Bert/hydra_taylor.py
```

- Deep ensemble vs hydra ensemble (circuit pruning):

```bash
python Bert/hydra_circuit.py
```

### Citation

If you find our work useful, please consider citing our paper:

```
@inproceedings{gabetniensembling,
  title={Ensembling Pruned Attention Heads For Uncertainty-Aware Efficient Transformers},
  author={Gabetni, Firas and Curci, Giuseppe and Pilzer, Andrea and Roy, Subhankar and Ricci, Elisa and Franchi, Gianni},
  booktitle={The Fourteenth International Conference on Learning Representations}
}
```
