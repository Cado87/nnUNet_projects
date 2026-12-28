"""Dice 3D por caso y media sobre las predicciones de nnU-Net hub.

Ejecutar dentro del Pod tras run_spleen_eval.sh:
    python compute_dice.py
"""
import glob
import os

import nibabel as nib
import numpy as np

PRED_DIR = "/workspace/eval_out"
LABEL_DIR = "/workspace/Task09_Spleen/labelsTr"


def main():
    dices = []
    for p in sorted(glob.glob(os.path.join(PRED_DIR, "*.nii.gz"))):
        name = os.path.basename(p)
        pred = nib.load(p)
        gt = nib.load(os.path.join(LABEL_DIR, name))
        a = pred.get_fdata() > 0
        b = gt.get_fdata() > 0
        assert a.shape == b.shape, (name, a.shape, b.shape)
        assert np.allclose(pred.affine, gt.affine), name
        dice = 2 * np.logical_and(a, b).sum() / (a.sum() + b.sum())
        dices.append(dice)
        print(name, "dice", round(float(dice), 4),
              "pred_vox", int(a.sum()), "gt_vox", int(b.sum()))
    print("MEAN DICE", round(float(np.mean(dices)), 4))


if __name__ == "__main__":
    main()
