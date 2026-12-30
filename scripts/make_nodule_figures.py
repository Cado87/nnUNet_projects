"""Figuras de 4 paneles para nodulos pulmonares: CT, GT, prediccion, superposicion.

Selecciona por caso el corte axial con mayor area de nodulo en la etiqueta GT
(ventana de pulmon). Anota el volumen total de GT y prediccion en mm^3.

Uso dentro del Pod:
    python make_nodule_figures.py --gt-dir /workspace/nnUNet_raw/Dataset237_LIDC/labelsTr \
        --img-dir /workspace/nnUNet_raw/Dataset237_LIDC/imagesTr \
        --pred-dir /workspace/hub_lidc/oof --out-dir /workspace/viz_lidc --max-cases 12
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--out-dir", default="/workspace/viz_lidc")
    ap.add_argument("--max-cases", type=int, default=12)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for pr in sorted(Path(args.pred_dir).glob("*.nii.gz")):
        if len(files) >= args.max_cases:
            break
        name = pr.name[:-7]
        gt_p = Path(args.gt_dir) / (name + ".nii.gz")
        img_p = Path(args.img_dir) / (name + "_0000.nii.gz")
        if not (gt_p.exists() and img_p.exists()):
            continue
        img_nii, gt_nii, pr_nii = nib.load(img_p), nib.load(gt_p), nib.load(pr)
        img, gt, pred = img_nii.get_fdata(), gt_nii.get_fdata(), pr_nii.get_fdata()
        if img.shape != gt.shape or img.shape != pred.shape:
            continue
        vv = abs(float(np.linalg.det(gt_nii.affine[:3, :3])))
        g = gt == 1
        r = pred > 0
        z = int(np.argmax(g.sum(axis=(0, 1))))
        ct, gs, rs = np.rot90(img[:, :, z]), np.rot90(g[:, :, z]), np.rot90(r[:, :, z])

        fig, ax = plt.subplots(1, 4, figsize=(12, 3.2), dpi=100)
        for a in ax:
            a.imshow(ct, cmap="gray", vmin=-1000, vmax=200)
            a.axis("off")
        ax[0].set_title("CT (z=%d)" % z)
        ax[1].imshow(np.ma.masked_where(~gs, gs), cmap="Greens", alpha=0.7)
        ax[1].set_title("GT (%.0f mm3)" % (g.sum() * vv))
        ax[2].imshow(np.ma.masked_where(~rs, rs), cmap="Reds", alpha=0.7)
        ax[2].set_title("nnU-Net (%.0f mm3)" % (r.sum() * vv))
        ov = np.zeros(gs.shape + (4,))
        ov[gs & rs] = [1, 1, 0, 0.65]     # amarillo: acierto
        ov[gs & ~rs] = [0, 1, 0, 0.9]     # verde: falso negativo
        ov[~gs & rs] = [1, 0, 0, 0.9]     # rojo: falso positivo
        ax[3].imshow(ov)
        ax[3].set_title("TP yellow / FN green / FP red")
        fig.suptitle(name, fontsize=11)
        fig.tight_layout()
        out = out_dir / (name + ".png")
        fig.savefig(out, dpi=100, bbox_inches="tight")
        plt.close(fig)
        files.append(out)

    ims = [Image.open(f).convert("RGB") for f in files]
    if ims:
        w = max(i.width for i in ims)
        ims = [i.resize((w, int(i.height * w / i.width))) for i in ims]
        for k in range(0, len(ims), 5):
            part = ims[k:k + 5]
            sheet = Image.new("RGB", (w, sum(i.height for i in part)), "white")
            y = 0
            for i in part:
                sheet.paste(i, (0, y))
                y += i.height
            sheet.save(out_dir / ("sheet_%d.png" % (k // 5 + 1)), optimize=True)
    print("VIZ_DONE", len(files), out_dir)


if __name__ == "__main__":
    main()
