#!/bin/sh
# Evaluación de nnU-Net hub sobre los mismos 10 casos de MSD Task09_Spleen
# usados en Monai_projects/Spleen segmentation (Dice 0.9066).
# Ejecutar dentro de un Pod con CUDA 13.2 + imagen runpod/pytorch:3.1.1-cu1320-torch2150-ubuntu2404
set -e

pip install -U nnunetv2

wget -c -O /workspace/Task09_Spleen.tar \
  https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar
tar -xf /workspace/Task09_Spleen.tar -C /workspace

# Mismos 10 casos que MONAI: sorted(glob("imagesTr/*.nii.gz"))[:10]
python -c '
import glob, os
a = sorted(glob.glob("/workspace/Task09_Spleen/imagesTr/*.nii.gz"))[:10]
os.makedirs("/workspace/eval_in", exist_ok=True)
for p in a:
    os.symlink(p, os.path.join("/workspace/eval_in", os.path.basename(p)))
print("casos:", [os.path.basename(p) for p in a])
'

mkdir -p /workspace/eval_out
nnUNetv2_hub predict msd-spleen -i /workspace/eval_in -o /workspace/eval_out
