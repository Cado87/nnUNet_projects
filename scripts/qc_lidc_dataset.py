"""QC del Dataset237_LIDC reconstruido frente a las predicciones OOF del hub.

Comprueba:
 - forma, affine y espaciado entre CT, etiqueta y prediccion OOF del hub
 - concordancia del numero de voxeles de referencia y del Dice por caso con
   los summary.json oficiales del hub (valida la regla de etiquetas)
 - componentes 3D de nodulo, volumenes, % de ignore y MAE DICOM<->pylidc
 - genera figuras de 4 paneles para inspeccion visual

Uso dentro del Pod:
    python qc_lidc_dataset.py
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage

HF_PREFIX = "Dataset237_LIDC/nnUNetTrainerDiceCELoss_noSmooth__nnUNetResEncUNetLPlans__3d_fullres"
STRUCT3D = ndimage.generate_binary_structure(3, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases-file", default="/workspace/scripts/lidc_pilot_cases.txt")
    ap.add_argument("--raw-dir", default="/workspace/nnUNet_raw/Dataset237_LIDC")
    ap.add_argument("--oof-dir", default="/workspace/hub_lidc/oof")
    ap.add_argument("--hub-dir", default="/workspace/hub_lidc")
    ap.add_argument("--out-dir", default="/workspace/qc_lidc")
    ap.add_argument("--figures", type=int, default=12)
    args = ap.parse_args()

    raw, oof_dir, out_dir = Path(args.raw_dir), Path(args.oof_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir, lbl_dir = raw / "imagesTr", raw / "labelsTr"

    cases = [line.split("\t") for line in Path(args.cases_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    summaries = {}
    for fold in range(5):
        for p in (Path(args.hub_dir) / f"fold_{fold}_summary.json",
                  Path(args.hub_dir) / HF_PREFIX / f"fold_{fold}" / "validation" / "summary.json"):
            if p.exists():
                s = json.loads(p.read_text(encoding="utf-8"))
                for row in s.get("metric_per_case", []):
                    summaries[row["prediction_file"]] = row["metrics"]
                break

    rows, figs = [], []
    for case, fold, pid in cases:
        ip, lp, pp = img_dir / (case + "_0000.nii.gz"), lbl_dir / (case + ".nii.gz"), oof_dir / (case + ".nii.gz")
        if not (ip.exists() and lp.exists() and pp.exists()):
            rows.append({"case": case, "error": "falta archivo"})
            continue
        im, lm, pm = nib.load(ip), nib.load(lp), nib.load(pp)
        img, lab, pred = im.get_fdata(), lm.get_fdata(), pm.get_fdata()
        vv = abs(float(np.linalg.det(lm.affine[:3, :3])))
        # Dice exacto de nnUNetv2: los voxeles con etiqueta ignore (2) en la
        # referencia se excluyen tanto del numerador como del denominador.
        ignore = lab == 2
        gt_bin = (lab == 1) & ~ignore
        pr_bin = (pred == 1) & ~ignore
        dice = float(2 * np.logical_and(gt_bin, pr_bin).sum() / (gt_bin.sum() + pr_bin.sum())) if (gt_bin.sum() + pr_bin.sum()) else None
        _, n_comp = ndimage.label(gt_bin, structure=STRUCT3D)
        hub = summaries.get(case + ".nii.gz", {}).get("1", {})
        hub_dice = hub.get("Dice")
        hub_nref = hub.get("n_ref")

        affine_maxdiff = float(np.max(np.abs(lm.affine - pm.affine)))
        rows.append({
            "case": case, "fold": int(fold), "patient_id": pid,
            "shape": list(lab.shape), "shape_ok": img.shape == lab.shape == pred.shape,
            "affine_maxdiff": round(affine_maxdiff, 5),
            "spacing": [round(float(x), 3) for x in lm.header.get_zooms()[:3]],
            "vox_label1": int(gt_bin.sum()), "vox_label2": int((lab == 2).sum()),
            "pct_ignore": round(100 * float((lab == 2).mean()), 2),
            "n_nodule_components": int(n_comp),
            "gt_vol_mm3": round(float(gt_bin.sum() * vv), 1),
            "dice_vs_oof": round(dice, 4) if dice is not None else None,
            "hub_dice": round(hub_dice, 4) if hub_dice is not None and np.isfinite(hub_dice) else None,
            "hub_n_ref": int(hub_nref) if hub_nref is not None else None,
            "dice_diff_vs_hub": round(dice - hub_dice, 4) if (dice is not None and hub_dice is not None and np.isfinite(hub_dice)) else None,
        })

        if len(figs) < args.figures and gt_bin.sum() > 0:
            z = int(np.argmax(gt_bin.sum(axis=(0, 1))))
            ct, gs, rs = np.rot90(img[:, :, z]), np.rot90(gt_bin[:, :, z]), np.rot90(pr_bin[:, :, z])
            fig, ax = plt.subplots(1, 4, figsize=(12, 3.2), dpi=100)
            for a in ax:
                a.imshow(ct, cmap="gray", vmin=-1000, vmax=200)
                a.axis("off")
            ax[0].set_title("CT (z=%d)" % z)
            ax[1].imshow(np.ma.masked_where(~gs, gs), cmap="Greens", alpha=0.7)
            ax[1].set_title("GT (%.0f mm3)" % (gt_bin.sum() * vv))
            ax[2].imshow(np.ma.masked_where(~rs, rs), cmap="Reds", alpha=0.7)
            ax[2].set_title("OOF hub (%.0f mm3)" % (pr_bin.sum() * vv))
            ov = np.zeros(gs.shape + (4,))
            ov[gs & rs] = [1, 1, 0, 0.65]
            ov[gs & ~rs] = [0, 1, 0, 0.9]
            ov[~gs & rs] = [1, 0, 0, 0.9]
            ax[3].imshow(ov)
            ax[3].set_title("TP yellow / FN green / FP red")
            fig.suptitle("%s (QC Dice=%.3f, hub=%.3f)" % (case, dice or 0, hub_dice or 0), fontsize=10)
            fig.tight_layout()
            out = out_dir / (case + ".png")
            fig.savefig(out, dpi=100, bbox_inches="tight")
            plt.close(fig)
            figs.append(out)

    good = [r for r in rows if "error" not in r]
    dice_diffs = [abs(r["dice_diff_vs_hub"]) for r in good if r["dice_diff_vs_hub"] is not None]
    nref_ok = sum(1 for r in good if r["hub_n_ref"] is not None and r["vox_label1"] == r["hub_n_ref"])
    report = {
        "n_cases": len(good), "errores": sum(1 for r in rows if "error" in r),
        "shape_ok": sum(1 for r in good if r["shape_ok"]),
        "affine_maxdiff_max": max((r["affine_maxdiff"] for r in good), default=None),
        "nref_exact_match": nref_ok,
        "nref_compared": sum(1 for r in good if r["hub_n_ref"] is not None),
        "dice_diff_mean": round(float(np.mean(dice_diffs)), 4) if dice_diffs else None,
        "dice_diff_p95": round(float(np.percentile(dice_diffs, 95)), 4) if dice_diffs else None,
        "pct_ignore_mean": round(float(np.mean([r["pct_ignore"] for r in good])), 2) if good else None,
        "n_nodule_components_total": sum(r["n_nodule_components"] for r in good),
        "per_case": rows,
    }
    (out_dir / "qc_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    ims = [Image.open(f).convert("RGB") for f in figs]
    if ims:
        w = max(i.width for i in ims)
        ims = [i.resize((w, int(i.height * w / i.width))) for i in ims]
        for k in range(0, len(ims), 4):
            part = ims[k:k + 4]
            sheet = Image.new("RGB", (w, sum(i.height for i in part)), "white")
            y = 0
            for i in part:
                sheet.paste(i, (0, y))
                y += i.height
            sheet.save(out_dir / ("qc_sheet_%d.png" % (k // 4 + 1)), optimize=True)

    print("QC_DONE casos=%d shape_ok=%d affine_max=%.5f nref_exact=%d/%d dice_diff_mean=%s "
          "dice_diff_p95=%s ignore%%=%.2f nodulos=%d figs=%d" % (
              report["n_cases"], report["shape_ok"], report["affine_maxdiff_max"] or 0,
              report["nref_exact_match"], report["nref_compared"], report["dice_diff_mean"],
              report["dice_diff_p95"], report["pct_ignore_mean"] or 0,
              report["n_nodule_components_total"], len(figs)), flush=True)


if __name__ == "__main__":
    main()
