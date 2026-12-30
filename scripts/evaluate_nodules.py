"""Evaluacion lesion-wise de segmentacion de nodulos pulmonares.

Compara una carpeta de predicciones contra las mascaras de referencia (0=fondo,
1=nodulo, 2=ignore) y reporta metricas con sentido clinico, no solo Dice:
sensibilidad por lesion y por paciente estratificada por diametro equivalente,
falsos positivos por TC, error de volumen (Bland-Altman) y Dice sobre voxeles
validos (excluye ignore).

Uso dentro del Pod:
    python evaluate_nodules.py --gt-dir /workspace/nnUNet_raw/Dataset237_LIDC/labelsTr \
        --pred-dir /workspace/hub_lidc/oof --out /workspace/metrics_hub_oof.json
"""

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

STRUCT3D = ndimage.generate_binary_structure(3, 3)  # 26-conectividad
BANDS = [(0.0, 6.0, "<=6mm"), (6.0, 10.0, "6-10mm"), (10.0, 1e9, ">10mm")]
BAND_NAMES = [b[2] for b in BANDS]


def lesions(mask: np.ndarray, voxel_vol_mm3: float, affine: np.ndarray):
    lab, n = ndimage.label(mask, structure=STRUCT3D)
    out = []
    if n == 0:
        return out, lab
    objs = ndimage.find_objects(lab)
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        coords = np.argwhere(lab[sl] == i) + np.array([s.start for s in sl])
        vol = len(coords) * voxel_vol_mm3
        equiv_d = float((6.0 * vol / np.pi) ** (1.0 / 3.0))
        xyz = coords.mean(axis=0)
        ctr = affine[:3, :3] @ xyz + affine[:3, 3]
        out.append({"id": i, "voxels": len(coords), "vol_mm3": vol,
                    "equiv_d_mm": equiv_d, "ctr_mm": ctr.tolist(), "slice": sl})
    return out, lab


def band_of(d_mm: float) -> str:
    for lo, hi, name in BANDS:
        if lo <= d_mm < hi:
            return name
    return BAND_NAMES[-1]


def case_metrics(gt_path: Path, pred_path: Path, max_dist_mm: float):
    gt_img = nib.load(gt_path)
    pr_img = nib.load(pred_path)
    gt = gt_img.get_fdata()
    pred = pr_img.get_fdata()
    if gt.shape != pred.shape:
        raise ValueError(f"Forma distinta: {gt_path.name} {gt.shape} vs {pred.shape}")
    affine = gt_img.affine
    voxel_vol = abs(float(np.linalg.det(affine[:3, :3])))

    valid = gt != 2                       # excluye voxeles ignore
    gt_bin = (gt == 1) & valid
    pr_bin = (pred == 1) & valid

    gt_les, _ = lesions(gt_bin, voxel_vol, affine)
    pr_les, _ = lesions(pr_bin, voxel_vol, affine)

    # Matching voraz por distancia de centros (mm), mas cercano primero
    pairs = []
    for g in gt_les:
        for p in pr_les:
            d = float(np.linalg.norm(np.array(g["ctr_mm"]) - np.array(p["ctr_mm"])))
            if d <= max_dist_mm:
                pairs.append((d, g["id"], p["id"]))
    pairs.sort()
    used_g, used_p, matched = set(), set(), []
    for d, gid, pid in pairs:
        if gid in used_g or pid in used_p:
            continue
        used_g.add(gid)
        used_p.add(pid)
        g = next(x for x in gt_les if x["id"] == gid)
        p = next(x for x in pr_les if x["id"] == pid)
        isl = tuple(slice(max(a.start, b.start), min(a.stop, b.stop))
                    for a, b in zip(g["slice"], p["slice"]))
        inter = (np.logical_and(gt_bin[isl], pr_bin[isl]).sum() * voxel_vol
                 if all(s.stop > s.start for s in isl) else 0.0)
        dice = 2 * inter / (g["vol_mm3"] + p["vol_mm3"]) if (g["vol_mm3"] + p["vol_mm3"]) else 0.0
        matched.append({
            "gt_vol_mm3": g["vol_mm3"], "pred_vol_mm3": p["vol_mm3"],
            "equiv_d_mm": g["equiv_d_mm"], "band": band_of(g["equiv_d_mm"]),
            "center_dist_mm": d, "lesion_dice": float(dice),
            "rel_vol_error": float((p["vol_mm3"] - g["vol_mm3"]) / g["vol_mm3"]),
        })

    tp = len(matched)
    fn = len(gt_les) - tp
    fp = len(pr_les) - tp
    dice_valid = float(2 * np.logical_and(gt_bin, pr_bin).sum() /
                       (gt_bin.sum() + pr_bin.sum())) if (gt_bin.sum() + pr_bin.sum()) else 1.0
    return {
        "case": gt_path.name[:-7] if gt_path.name.endswith(".nii.gz") else gt_path.stem,
        "gt_lesions": len(gt_les), "pred_lesions": len(pr_les),
        "tp": tp, "fn": fn, "fp": fp,
        "lesion_sensitivity": (tp / len(gt_les)) if gt_les else None,
        "fp_per_scan": fp,
        "dice_valid": dice_valid,
        "gt_vol_mm3": sum(x["vol_mm3"] for x in gt_les),
        "pred_vol_mm3": sum(x["vol_mm3"] for x in pr_les),
        "matched": matched,
        "all_gt": [{"vol_mm3": g["vol_mm3"], "equiv_d_mm": g["equiv_d_mm"],
                    "band": band_of(g["equiv_d_mm"]), "detected": g["id"] in used_g}
                   for g in gt_les],
    }


def aggregate(results):
    all_gt = sum(r["gt_lesions"] for r in results)
    all_tp = sum(r["tp"] for r in results)
    all_fp = sum(r["fp"] for r in results)
    bands = {}
    for name in BAND_NAMES:
        gt_b = sum(1 for r in results for g in r["all_gt"] if g["band"] == name)
        tp_b = sum(1 for r in results for g in r["all_gt"] if g["band"] == name and g["detected"])
        bands[name] = {"gt": gt_b, "tp": tp_b,
                       "sensitivity": (tp_b / gt_b) if gt_b else None}
    patients_with_gt = [r for r in results if r["gt_lesions"] > 0]
    patient_sens = (sum(1 for r in patients_with_gt if r["tp"] > 0) / len(patients_with_gt)
                    if patients_with_gt else None)
    errs = np.array([m["rel_vol_error"] for r in results for m in r["matched"]])
    diffs = np.array([m["pred_vol_mm3"] - m["gt_vol_mm3"] for r in results for m in r["matched"]])
    means = np.array([(m["pred_vol_mm3"] + m["gt_vol_mm3"]) / 2 for r in results for m in r["matched"]])
    bland = {"n": len(diffs), "mean_diff_mm3": float(diffs.mean()) if len(diffs) else None,
             "loa_mm3": [float(diffs.mean() - 1.96 * diffs.std()), float(diffs.mean() + 1.96 * diffs.std())]
             if len(diffs) else None,
             "median_abs_rel_error_pct": float(np.median(np.abs(errs)) * 100) if len(errs) else None}
    if len(means) and means.mean() != 0:
        bland["mean_diff_pct_of_mean_vol"] = float(100 * diffs.mean() / means.mean())
    return {
        "cases": len(results), "gt_lesions": all_gt, "pred_lesions": all_tp + all_fp,
        "tp": all_tp, "fn": all_gt - all_tp, "fp": all_fp,
        "lesion_sensitivity": all_tp / all_gt if all_gt else None,
        "patient_sensitivity": patient_sens,
        "fp_per_scan": all_fp / len(results) if results else None,
        "mean_dice_valid": float(np.mean([r["dice_valid"] for r in results])) if results else None,
        "sensitivity_by_band": bands,
        "bland_altman_volume": bland,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--max-center-dist-mm", type=float, default=10.0)
    ap.add_argument("--cases-file", default=None, help="lista opcional caso\\tfold\\tPatientID")
    args = ap.parse_args()

    gt_dir, pred_dir = Path(args.gt_dir), Path(args.pred_dir)
    names = None
    if args.cases_file:
        names = {line.split("\t")[0] for line in Path(args.cases_file).read_text().splitlines() if line.strip()}
    results = []
    for pr in sorted(pred_dir.glob("*.nii.gz")):
        case = pr.name[:-7] if pr.name.endswith(".nii.gz") else pr.stem
        if names is not None and case not in names:
            continue
        gt = gt_dir / (case + ".nii.gz")
        if not gt.exists():
            continue
        results.append(case_metrics(gt, pr, args.max_center_dist_mm))

    payload = {"config": {"max_center_dist_mm": args.max_center_dist_mm,
                          "gt_dir": str(gt_dir), "pred_dir": str(pred_dir)},
               "aggregate": aggregate(results), "per_case": results}
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["case", "gt_vol_mm3", "pred_vol_mm3", "equiv_d_mm", "band",
                        "center_dist_mm", "lesion_dice", "rel_vol_error"])
            for r in results:
                for m in r["matched"]:
                    w.writerow([r["case"], m["gt_vol_mm3"], m["pred_vol_mm3"], m["equiv_d_mm"],
                                m["band"], m["center_dist_mm"], m["lesion_dice"], m["rel_vol_error"]])
    a = payload["aggregate"]
    print(f"EVAL_DONE casos={a['cases']} GT={a['gt_lesions']} TP={a['tp']} FN={a['fn']} FP={a['fp']} "
          f"sens_lesion={a['lesion_sensitivity']} sens_paciente={a['patient_sensitivity']} "
          f"FP/scan={a['fp_per_scan']} dice_valid={a['mean_dice_valid']} "
          f"bandas={ {k: v['sensitivity'] for k, v in a['sensitivity_by_band'].items()} } -> {args.out}")


if __name__ == "__main__":
    main()
