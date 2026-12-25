# MSD-Brain Code Snapshot

This directory contains the current MSD-Brain implementation snapshot for SREFormer.

The code is being cleaned for the official release. The current snapshot keeps the main components available for inspection:

- `architectures/`: SegFormer3D/SREFormer-related architecture code.
- `dataloaders/`: MSD-Brain dataset loader.
- `augmentations/`: training augmentation utilities.
- `losses/`: Dice loss and segmentation losses.
- `optimizers/`: optimizer and scheduler helpers.
- `train_scripts/`: distributed training utilities.
- `metrics/`: segmentation metrics and profiling helpers.
- `experiments/exp_agent_stage34_register_bs2_dim256/`: MSD-Brain experiment configuration.

Large datasets and checkpoints are not included in Git.
