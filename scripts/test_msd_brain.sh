#!/usr/bin/env bash
set -e

python test.py --dataset msd_brain --checkpoint checkpoints/msd_brain_best.pth
