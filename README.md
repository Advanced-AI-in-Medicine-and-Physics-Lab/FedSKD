# FedSKD

Official PyTorch implementation of **FedSKD: Aggregation-Free Model-Heterogeneous Federated Learning via Multidimensional Similarity Knowledge Distillation for Medical Image Classification**.

FedSKD is an aggregation-free, model-heterogeneous federated learning framework for medical image classification. Instead of relying on centralized model aggregation or requiring identical client architectures, FedSKD circulates heterogeneous client models across institutions and performs bidirectional multidimensional similarity knowledge distillation over batch-level, spatial/voxel-level, and anatomical region-level feature relations.

## Paper

**Title:** FedSKD: Aggregation-Free Model-Heterogeneous Federated Learning via Multidimensional Similarity Knowledge Distillation for Medical Image Classification  
**Authors:** Ziqiao Weng, Weidong Cai, Bo Zhou  
**Journal:** IEEE Transactions on Neural Networks and Learning Systems  
**Year:** 2026  
**DOI:** 10.1109/TNNLS.2026.3684321

### Abstract

Federated learning enables collaborative model training across institutions without directly sharing private medical data. Model-heterogeneous federated learning further allows each client to use a personalized architecture, but many existing methods still depend on centralized aggregation, shared components, or public proxy data, which limits scalability and flexibility in realistic medical scenarios. FedSKD addresses this problem with an aggregation-free peer-to-peer training framework in which heterogeneous client models are circulated across clients and mutually optimized through multidimensional similarity knowledge distillation. Specifically, FedSKD aligns feature similarity patterns from multiple perspectives, including batch-wise sample relations, spatial/voxel-wise feature distributions, and anatomical region-wise representations. This design encourages cross-client knowledge transfer while preserving model heterogeneity and reducing model drift and knowledge dilution. Experiments on medical image classification tasks, including fMRI-based autism spectrum disorder diagnosis, demonstrate that FedSKD improves both personalized client performance and global generalization compared with representative federated learning baselines.

## Overall Framework

Place the framework figure here after adding the image file to the repository.

```markdown
![FedSKD framework](assets/framework.png)
```

Suggested repository layout for the figure:

```text
assets/
└── framework.png
```

## Code Structure

```text
FedSKD/
├── train_kd.py                     # Main training entry for FedSKD
├── dataset.py                      # ASD 3D volume dataset and preprocessing
├── resnet_kd.py                    # 3D ResNet backbone returning logits and feature maps
├── config.py                       # Default experiment configuration
├── data_splits_geo_location.json   # Five-fold center-wise data split file
├── atlas/
│   └── aal_roi_atlas_resampled.nii.gz  # Atlas used for region-wise/ROI KD
├── checkpoint/                     # Training outputs, checkpoints, and TensorBoard logs
└── README.md
```

### Main Files

- `train_kd.py`: training entry point. It implements five-fold cross validation, four-client federated training, model circulation, local training, KD training, validation, checkpoint saving, and final metric summarization.
- `dataset.py`: dataset loader for ASD `.npz` files. Each sample is expected to contain four 3D functional imaging channels: `degree_weighted`, `lfcd`, `reho`, and `vmhc`, together with `label`.
- `resnet_kd.py`: 3D ResNet implementation. The forward pass returns both classification logits and intermediate feature maps for multidimensional similarity KD.
- `config.py`: lightweight default configuration. Most hyperparameters can also be overridden from the command line.

## Data Preparation

The current training script expects a center-wise five-fold split JSON file, by default:

```text
data_splits_geo_location.json
```

The expected structure is:

```json
{
  "center_1": {
    "split_1": {
      "train": ["/path/to/sample_001.npz"],
      "test": ["/path/to/sample_101.npz"]
    }
  },
  "center_2": {},
  "center_3": {},
  "center_4": {}
}
```

Each `.npz` sample should contain:

```text
degree_weighted, lfcd, reho, vmhc, label
```

For atlas/ROI knowledge distillation, place the atlas file at:

```text
./atlas/aal_roi_atlas_resampled.nii.gz
```

or specify a custom path with `--atlas-path`.

## Environment

A typical environment should include:

```bash
pip install numpy scikit-learn tensorboard colorama SimpleITK monai
```

Install PyTorch according to your CUDA version from the official PyTorch instructions.

If using atlas/ROI KD, `torch-scatter` is required:

```bash
pip install torch-scatter
```

Depending on your CUDA/PyTorch version, installing `torch-scatter` from the official PyG wheel index may be necessary.

## Running

### Default Training

```bash
python train_kd.py
```

This uses the default setting:

- 5-fold cross validation
- 4 clients/centers
- heterogeneous 3D ResNet-10 clients with base channels `64,62,60,58`
- 40 communication rounds
- 20 epochs per communication round
- validation every 5 epochs
- multidimensional KD with `atlas`, `spatial`, and `batch` similarity losses

### Specify GPU

```bash
python train_kd.py --gpu 0
```

### Common Hyperparameter Overrides

```bash
python train_kd.py \
  --gpu 0 \
  --batch-size 8 \
  --commu-times 40 \
  --epoch-per-commu 20 \
  --validation-interval 5 \
  --kd-start-epoch 0 \
  --kd-weight 1.0
```

### Change KD Types

Use all three KD dimensions:

```bash
python train_kd.py --kd-types atlas,spatial,batch
```

Use only spatial and batch KD:

```bash
python train_kd.py --kd-types spatial,batch
```

### Change KD Layers

The layer format is:

```text
batch_layers|spatial_layers|atlas_layers
```

Example:

```bash
python train_kd.py --kd-layers '0,1,2,3|2,3|0,1,2,3'
```

### Homogeneous Model Baseline

```bash
python train_kd.py --same-model
```

### Custom Heterogeneous Client Widths

```bash
python train_kd.py --client-channels 64,56,48,40
```

### Disable Mixed Precision

```bash
python train_kd.py --no-amp
```

### View All Options

```bash
python train_kd.py --help
```

## Outputs

By default, results are saved to:

```text
checkpoint/model_hetero/
├── checkpoint/
│   ├── model_split_1.pt
│   ├── model_split_2.pt
│   └── ...
└── log/
```

TensorBoard logs can be viewed with:

```bash
tensorboard --logdir checkpoint/model_hetero/log
```

## Citation

If this code is useful for your research, please cite our paper:

```bibtex
@ARTICLE{11491896,
  author={Weng, Ziqiao and Cai, Weidong and Zhou, Bo},
  journal={IEEE Transactions on Neural Networks and Learning Systems}, 
  title={FedSKD: Aggregation-Free Model-Heterogeneous Federated Learning via Multidimensional Similarity Knowledge Distillation for Medical Image Classification}, 
  year={2026},
  volume={},
  number={},
  pages={1-15},
  keywords={Broadcasting;Radio broadcasting;Broadcast technology;Frequency modulation;Filtering;Circuits and systems;Filters;Oscillators;Peer-to-peer computing;Pixel;Classification;data privacy;feature alignment;knowledge distillation;model-heterogeneous federated learning (FL)},
  doi={10.1109/TNNLS.2026.3684321}}
```
