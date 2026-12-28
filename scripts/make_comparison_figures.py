"""Figuras comparativas: CT, etiqueta GT, predicción nnU-Net y superposición.

Selecciona por caso el corte axial con mayor área de bazo en la etiqueta.
Ejecutar dentro del Pod tras run_spleen_eval.sh:
    python make_comparison_figures.py
Guarda 10 PNG individuales y 2 láminas de 5 casos en /workspace/viz.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from PIL import Image

IMAGE_DIR = "/workspace/Task09_Spleen/imagesTr"
LABEL_DIR = "/workspace/Task09_Spleen/labelsTr"
PRED_DIR = "/workspace/eval_out"
OUT_DIR = "/workspace/viz"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = []
    for p in sorted(glob.glob(os.path.join(PRED_DIR, "*.nii.gz"))):
        name = os.path.basename(p)[:-7]
        img = nib.load(os.path.join(IMAGE_DIR, name + ".nii.gz")).get_fdata()
        gt = nib.load(os.path.join(LABEL_DIR, name + ".nii.gz")).get_fdata() > 0
        pred = nib.load(p).get_fdata() > 0
        z = int(np.argmax(gt.sum(axis=(0, 1))))

        ct, g, r = np.rot90(img[:, :, z]), np.rot90(gt[:, :, z]), np.rot90(pred[:, :, z])
        slice_dice = 2 * np.logical_and(r, g).sum() / (r.sum() + g.sum())

        fig, ax = plt.subplots(1, 4, figsize=(11, 3), dpi=100)
        for a in ax:
            a.imshow(ct, cmap="gray", vmin=-57, vmax=164)
            a.axis("off")
        ax[0].set_title("CT (z=%d)" % z)
        ax[1].imshow(np.ma.masked_where(~g, g), cmap="Greens", alpha=0.6)
        ax[1].set_title("Ground truth")
        ax[2].imshow(np.ma.masked_where(~r, r), cmap="Reds", alpha=0.6)
        ax[2].set_title("nnU-Net pred")
        ov = np.zeros(g.shape + (4,))
        ov[g & r] = [1, 1, 0, 0.65]      # amarillo: acierto
        ov[g & ~r] = [0, 1, 0, 0.9]      # verde: falso negativo
        ov[~g & r] = [1, 0, 0, 0.9]      # rojo: falso positivo
        ax[3].imshow(ov)
        ax[3].set_title("Overlap: yellow / FN green / FP red")
        fig.suptitle("%s   slice Dice = %.4f" % (name, slice_dice), fontsize=11)
        fig.tight_layout()
        out = os.path.join(OUT_DIR, name + ".png")
        fig.savefig(out, dpi=100, bbox_inches="tight")
        plt.close(fig)
        files.append(out)

    ims = [Image.open(f).convert("RGB") for f in files]
    w = max(i.width for i in ims)
    ims = [i.resize((w, int(i.height * w / i.width))) for i in ims]
    for k in range(2):
        part = ims[k * 5:(k + 1) * 5]
        sheet = Image.new("RGB", (w, sum(i.height for i in part)), "white")
        y = 0
        for i in part:
            sheet.paste(i, (0, y))
            y += i.height
        sheet.save(os.path.join(OUT_DIR, "sheet_%d.png" % (k + 1)), optimize=True)
    print("VIZ_DONE", len(files))


if __name__ == "__main__":
    main()
