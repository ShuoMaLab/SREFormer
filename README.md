# SREFormer

[![Paper](https://img.shields.io/badge/Status-under%20review-blue)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This is the official reproducibility repository for **"SREFormer: Selective Representation Enhancement for Lightweight 3D Medical Image Segmentation"**.

## Overall Framework

<p align="center">
  <img src="assets/framework-1218.png" alt="SREFormer overall framework" width="95%">
</p>

<details>
<summary>Abstract</summary>

<p align="justify">
Accurate volumetric medical image segmentation requires effective anatomical context modeling and precise spatial representation, particularly for structures with indistinct boundaries and substantial morphological variability. However, lightweight architectures often constrain contextual representation and spatial detail recovery through simplified feature interactions and compact decoding structures. To address these limitations, we propose SREFormer, a lightweight three-dimensional medical image segmentation network based on selective representation enhancement. Specifically, Register-Augmented Context Attention (RACA) is introduced into the deeper encoder stages to facilitate global feature interactions through input-dependent agent tokens and learnable registers. A Boundary-Structure Refinement Module (BSRM) is further incorporated into the decoder to selectively refine spatial representations through boundary-supervised residual updates. Experiments on three public MRI and CT datasets demonstrate that SREFormer achieves mean Dice scores of 84.10%, 92.83%, and 80.85% on the Medical Segmentation Decathlon brain tumor dataset (MSD-Brain), ACDC, and Synapse, respectively, outperforming SegFormer3D by 2.23, 2.52, and 1.67 percentage points while maintaining a compact model size of 4.43 million parameters. These results highlight the potential of targeted representation enhancement for improving segmentation accuracy without substantially increasing model size.
</p>

</details>

## News ✨

- **2026-10-07:** The project is quickly updated👋
- **2026-10-07:** We release the Codebase of SREFormer

## Table of Contents

- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Usage](#usage)
  - [Training](#training)
  - [Trained Weights](#trained-weights)
- [Citation](#citation)

## Installation

SREFormer is developed based on `python==3.10.19`, `torch==2.11.0`, and `cuda==12.8`.

Clone the repository:

```bash
git clone https://github.com/ShuoMaLab/SREFormer.git
cd SREFormer
```

Create a conda environment (recommended):

```bash
conda create -n SREFormer python=3.10.19 -y
conda activate SREFormer
```

Install the package:

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

## Dataset Preparation

The experiments are organized around three public 3D medical segmentation datasets.

| Dataset | Task | Classes |
| --- | --- | --- |
| **MSD&#8209;Brain** | Brain tumor segmentation | WT, TC, ET |
| **ACDC** | Cardiac MRI segmentation | RV, MYO, LV |
| **Synapse** | Multi-organ abdominal CT segmentation | Aorta, liver, left kidney, right kidney, gallbladder, pancreas, spleen, stomach |

We provide the details about dataset notes in [datasets/README.md](datasets/README.md).

## Usage

### Training

```bash
cd SREFormer
python -m accelerate.commands.launch --config_file ./gpu_accelerate.yaml ./run_experiment.py --config ./experiments/msd_brain/exp_agent_stage34_register_bs2/config.yaml
# Replace the dataset path in the configuration file with your actual MSD-Brain dataset path.
```

### Trained Weights

You can download the trained weights from [Google Drive](https://drive.google.com/drive/folders/1kk7kzhtD5HtuDSR1qx1-9zq4JjymwqYB?usp=drive_link).

## Citation

If you find this repository useful, please cite our paper after publication:

```bibtex
@article{sreformer2026,
  title   = {SREFormer: Selective Representation Enhancement for Lightweight 3D Medical Image Segmentation},
  author  = {Rui Wang and Shuo Ma and Guibin Chen and Lili Guo},
  journal = {Computerized Medical Imaging and Graphics},
  year    = {2026},
  note    = {Under review}
}
```

## Acknowledgements

We are very grateful for the excellent works [SegFormer3D](https://github.com/OSUPCVLab/SegFormer3D), [UNETR](https://github.com/Project-MONAI/research-contributions/tree/main/UNETR), and [Transformer](https://arxiv.org/abs/1706.03762), which have provided the basis for our framework.

## License

This project is released under the [MIT License](LICENSE).
