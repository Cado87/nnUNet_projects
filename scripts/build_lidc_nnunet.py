"""Construye el Dataset237_LIDC del piloto con la regla oficial de MIC-DKFZ.

Porta la logica de nnunetv2/dataset_conversion/Dataset237_LIDC.py (master) a
las imagenes DICOM descargadas para los 150 casos del piloto, usando la
geometria de la prediccion OOF del hub como cuadricula de referencia (equivale
a la geometria de Dataset022_LIDC, que no se descarga):
  - Cada lector aporta la union de sus contornos 'nodule >= 3 mm', rellenos y
    SIN los pixeles del contorno (el contorno es el primer pixel fuera del
    nodulo), eliminando regions inclusion=FALSE.
  - 1 (nodule): voxeles en las mascaras de >= 2 lectores.
  - 2 (ignore): nodulos de un solo lector dilatados 3 voxeles + bola de 3 mm
    alrededor de cada marca 'nodule < 3 mm'; ignore nunca toca la etiqueta 1.
  - 0 (fondo): resto, incluidas las marcas 'non-nodule'.

Selecciona entre las series DICOM anotadas la que mejor coincide con la
geometria in-plane y la cuadricula z del OOF del hub, y mapea los cortes DICOM
a esa cuadricula (por posicion z en series regulares, por contenido de pixeles
o interpolacion en series irregulares/truncadas).

Uso dentro del Pod:
    python build_lidc_nnunet.py
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import SimpleITK as sitk
from scipy import ndimage
from skimage.draw import polygon
from skimage.morphology import ball

NS = "{http://www.nih.gov}"
CORRECTION_XML = "161-resubmitted-correction-3-9-12.xml"
MIN_READERS = 2
IGNORE_DILATION_VOXELS = 3
POINT_IGNORE_RADIUS_MM = 3.0
STRUCT3D = ndimage.generate_binary_structure(3, 3)


# --- Parseo de XML (idempotente con Dataset237_LIDC.py) ---

def _text(element, tag):
    return element.find(NS + tag).text.strip()


def _parse_session(session):
    contours, points, non_nodules = [], [], []
    for nodule in session.findall(NS + "unblindedReadNodule"):
        rois = [{"sop_uid": _text(roi, "imageSOP_UID"),
                 "z": float(_text(roi, "imageZposition")),
                 "inclusion": _text(roi, "inclusion").upper() == "TRUE",
                 "xy": [(int(e.find(NS + "xCoord").text), int(e.find(NS + "yCoord").text))
                        for e in roi.findall(NS + "edgeMap")]}
                for roi in nodule.findall(NS + "roi")]
        characteristics = nodule.find(NS + "characteristics")
        characteristics = None if characteristics is None or len(characteristics) == 0 else \
            {c.tag.replace(NS, ""): int(c.text) for c in characteristics}
        annotation = {"xml_id": _text(nodule, "noduleID"), "characteristics": characteristics, "rois": rois}
        if len(rois) == 1 and len(rois[0]["xy"]) == 1:
            points.append(annotation)
        else:
            contours.append(annotation)
    for non_nodule in session.findall(NS + "nonNodule"):
        locus = non_nodule.find(NS + "locus")
        non_nodules.append({"xml_id": _text(non_nodule, "nonNoduleID"), "characteristics": None,
                            "rois": [{"sop_uid": _text(non_nodule, "imageSOP_UID"),
                                      "z": float(_text(non_nodule, "imageZposition")), "inclusion": True,
                                      "xy": [(int(_text(locus, "xCoord")), int(_text(locus, "yCoord")))]}]})
    return {"contours": contours, "points": points, "non_nodules": non_nodules}


def load_ct_reads(xml_folder: Path):
    reads = {}
    for f in sorted((xml_folder / "tcia-lidc-xml").glob("**/*.xml")):
        root = ET.parse(f).getroot()
        if root.tag != NS + "LidcReadMessage":
            continue
        uid = _text(root.find(NS + "ResponseHeader"), "SeriesInstanceUid")
        if uid not in reads:
            reads[uid] = (str(f.relative_to(xml_folder)), [s for s in root.findall(NS + "readingSession")])
    corr = xml_folder / CORRECTION_XML
    if corr.exists():
        root = ET.parse(corr).getroot()
        uid = _text(root.find(NS + "ResponseHeader"), "SeriesInstanceUid")
        reads[uid] = (CORRECTION_XML, root.findall(NS + "readingSession"))
    return {k: (f, [_parse_session(s) for s in sessions]) for k, (f, sessions) in reads.items()}


# --- Rasterizacion y etiquetas (idempotente con Dataset237_LIDC.py) ---

def rasterize_contour_annotation(annotation, shape_zyx):
    """Indices planos de los voxeles interiores (sin contorno) y con contorno."""
    plane = shape_zyx[1:]
    by_slice = defaultdict(list)
    for roi in annotation["rois"]:
        by_slice[roi["slice"]].append(roi)
    mask, mask_with_outline = [], []
    for k, rois in by_slice.items():
        inside, with_outline, excluded = (np.zeros(plane, bool) for _ in range(3))
        for roi in rois:
            xy = np.array(roi["xy"])
            outline = np.zeros(plane, bool)
            outline[np.clip(xy[:, 1], 0, plane[0] - 1), np.clip(xy[:, 0], 0, plane[1] - 1)] = True
            filled = np.zeros(plane, bool)
            if len(xy) >= 3:
                filled[polygon(xy[:, 1], xy[:, 0], plane)] = True
            if roi["inclusion"]:
                inside |= filled & ~outline
                with_outline |= filled | outline
            else:
                excluded |= filled | outline
        for target, m in ((mask, inside & ~excluded), (mask_with_outline, with_outline)):
            yy, xx = np.nonzero(m)
            target.append(np.ravel_multi_index((np.full_like(yy, k), yy, xx), shape_zyx))
    return (np.unique(np.concatenate(mask)) if mask else np.array([], dtype=np.int64),
            np.unique(np.concatenate(mask_with_outline)) if mask_with_outline else np.array([], dtype=np.int64))


def dilate(mask, structure):
    r = structure.shape[0] // 2
    labeled, _ = ndimage.label(mask)
    out = np.zeros_like(mask)
    for bbox in ndimage.find_objects(labeled):
        if bbox is None:
            continue
        bbox = tuple(slice(max(s.start - r, 0), min(s.stop + r, dim)) for s, dim in zip(bbox, mask.shape))
        out[bbox] |= ndimage.binary_dilation(mask[bbox], structure)
    return out


def _point_ball_offsets(spacing_zyx, radius_mm):
    r = [int(np.ceil(radius_mm / s)) for s in spacing_zyx]
    grid = np.stack(np.meshgrid(*[np.arange(-ri, ri + 1) for ri in r], indexing="ij"), -1).reshape(-1, 3)
    return grid[np.linalg.norm(grid * np.array(spacing_zyx), axis=1) <= radius_mm]


def make_labels(readers, num_readers, small_nodules_zyx, spacing_zyx):
    count = sum(((readers >> r) & 1).astype(np.uint8) for r in range(num_readers))
    seg = (count >= MIN_READERS).astype(np.uint8)
    near_label_1 = dilate(seg == 1, np.ones((3, 3, 3), bool))
    single = count == 1
    components, _ = ndimage.label(single | (seg == 1), STRUCT3D)
    single &= ~np.isin(components, np.unique(components[seg == 1]))
    ignore = dilate(single, ball(IGNORE_DILATION_VOXELS).astype(bool))
    offsets = _point_ball_offsets(spacing_zyx, POINT_IGNORE_RADIUS_MM)
    shape = np.array(seg.shape)
    for zyx in small_nodules_zyx:
        idx = np.array(zyx) + offsets
        ok = np.all((idx >= 0) & (idx < shape), axis=1)
        idx = tuple(idx[ok].T)
        if len(idx[0]) and not near_label_1[idx].any():
            ignore[idx] = True
    seg[ignore & ~near_label_1] = 2
    return seg, count


# --- Mapeo DICOM <-> cuadricula del OOF ---

def _hounsfield(header):
    ds = pydicom.dcmread(header.filename)
    return np.round(ds.pixel_array * float(ds.get("RescaleSlope", 1)) +
                    float(ds.get("RescaleIntercept", 0))).astype(np.int32)


def sorted_headers(series_dir: Path):
    headers = [pydicom.dcmread(str(f), stop_before_pixels=True) for f in sorted(series_dir.glob("*.dcm"))]
    if not headers or any(h.Modality != "CT" for h in headers):
        return []
    headers.sort(key=lambda h: float(h.ImagePositionPatient[2]))
    return headers


def oof_grid(oof_path: Path):
    """(size_xyz, spacing_xyz, direction_lps_9, origin_lps_3, aff_ras) desde el OOF del hub."""
    img = nib.load(oof_path)
    aff_ras = img.affine.astype(np.float64)
    spacing_xyz = tuple(float(x) for x in img.header.get_zooms()[:3])
    aff_lps = aff_ras.copy()
    aff_lps[:2, :] *= -1  # RAS -> LPS
    direction = (aff_lps[:3, :3] / np.array(spacing_xyz)).ravel().tolist()
    origin = aff_lps[:3, 3].tolist()
    return tuple(img.shape[:3]), spacing_xyz, tuple(direction), tuple(origin), aff_ras


def in_plane_match(headers, origin, spacing, size, direction):
    """Misma orientacion in-plane, matriz, pixel spacing y primer pixel (x,y)."""
    image_orientation = np.array(direction).reshape(3, 3)[:, :2].T.ravel()
    return all(np.allclose(np.array(h.ImageOrientationPatient, float), image_orientation, atol=1e-4) and
               (h.Columns, h.Rows) == tuple(size[:2]) and
               np.allclose((float(h.PixelSpacing[1]), float(h.PixelSpacing[0])), spacing[:2], rtol=1e-4) and
               np.allclose(np.array(h.ImagePositionPatient[:2], float), origin[:2], atol=1e-2)
               for h in headers)


def select_series(pid, reads, grid):
    """Elige la serie DICOM anotada que coincide con la cuadricula del OOF."""
    size, spacing, direction, origin, _ = grid
    patient_dir = Path("/workspace/LIDC-IDRI") / pid
    candidates = []
    for series_dir in sorted(patient_dir.glob("*/*")):
        headers = sorted_headers(series_dir)
        if not headers:
            continue
        uid = str(headers[0].SeriesInstanceUID).strip()
        if uid not in reads:
            continue
        match = in_plane_match(headers, origin, spacing, size, direction)
        z = np.array([float(h.ImagePositionPatient[2]) for h in headers])
        z_span = max(abs(z.min() - origin[2]), abs(z.max() - (origin[2] + (size[2] - 1) * spacing[2])))
        score = (0 if match else 1, round(z_span, 2), abs(len(headers) - size[2]))
        candidates.append((score, uid, series_dir, headers))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0]


def map_to_grid(headers, grid):
    """(array_zyx, sop_to_slice, issues) sobre la cuadricula del OOF."""
    size, spacing, direction, origin, _ = grid
    Z, Y, X = size[2], size[1], size[0]
    zs = np.array([float(h.ImagePositionPatient[2]) for h in headers])
    k_z = (zs - origin[2]) / spacing[2]
    regular = (len(headers) == Z and len({round(k) for k in k_z}) == Z and
               all(abs(k - round(k)) <= 0.05 and 0 <= round(k) < Z for k in k_z))

    array = np.zeros((Z, Y, X), np.int32)
    filled = np.zeros(Z, bool)
    sop_to_slice = {}
    issues = []

    if regular:
        for h, k in zip(headers, np.round(k_z).astype(int)):
            array[k] = _hounsfield(h)
            filled[k] = True
            sop_to_slice[str(h.SOPInstanceUID).strip()] = k
        return array, sop_to_slice, issues

    # Serie irregular o truncada: agrupar por posicion z de la cuadricula.
    # En z repetidos (dos adquisiciones) se conserva el corte mas coherente
    # con sus vecinos; los cortes ausentes se rellenan por interpolacion.
    by_k = defaultdict(list)
    for h, k in zip(headers, k_z):
        ki = int(round(k))
        if 0 <= ki < Z and abs(k - ki) <= 0.25:
            by_k[ki].append(h)

    # Primero los k con un unico corte (ancla)
    for ki, hs in by_k.items():
        if len(hs) == 1:
            array[ki] = _hounsfield(hs[0])
            filled[ki] = True
            sop_to_slice[str(hs[0].SOPInstanceUID).strip()] = ki

    # Despues los k repetidos: elegir el corte con menor diferencia a vecinos
    for ki, hs in by_k.items():
        if len(hs) < 2:
            continue
        neighbors = [array[j].astype(np.float32) for j in (ki - 1, ki + 1) if 0 <= j < Z and filled[j]]
        hu_list = [_hounsfield(h) for h in hs]
        if neighbors:
            ref = np.mean(neighbors, axis=0)
            best = int(np.argmin([np.mean(np.abs(hu - ref)) for hu in hu_list]))
        else:
            best = 0
        array[ki] = hu_list[best]
        filled[ki] = True
        sop_to_slice[str(hs[best].SOPInstanceUID).strip()] = ki

    missing = np.nonzero(~filled)[0]
    for m in missing:
        prev = next((j for j in range(m - 1, -1, -1) if filled[j]), None)
        nxt = next((j for j in range(m + 1, Z) if filled[j]), None)
        if prev is not None and nxt is not None:
            array[m] = np.round((array[prev].astype(np.float32) + array[nxt].astype(np.float32)) / 2)
            filled[m] = True
        elif prev is not None:
            array[m] = array[prev]
            filled[m] = True
        elif nxt is not None:
            array[m] = array[nxt]
            filled[m] = True

    issues.append(f"serie irregular/truncada: {len(headers)} cortes DICOM para {Z} cortes de imagen; "
                  f"{len(headers) - len(sop_to_slice)} cortes DICOM no mapeados, "
                  f"{int((~filled).sum())} cortes de imagen sin corte DICOM exacto")
    return array, sop_to_slice, issues


def build_case(case, pid, reads, grid, out_img: Path, out_lbl: Path):
    score, series_uid, series_dir, headers = select_series(pid, reads, grid)
    size, spacing, direction, origin, _ = grid
    array_zyx, sop_to_slice, issues = map_to_grid(headers, grid)
    shape_zyx, spacing_zyx = array_zyx.shape, spacing[::-1]
    series_z = np.array([float(h.ImagePositionPatient[2]) for h in headers])
    series_sops = [str(h.SOPInstanceUID).strip() for h in headers]
    series_sop_set = set(series_sops)
    xml_file, sessions = reads[series_uid]

    def locate(roi):
        if roi["sop_uid"] in series_sop_set:
            return "uid", sop_to_slice.get(roi["sop_uid"])
        same_z = np.nonzero(np.abs(series_z - roi["z"]) < 0.01)[0]
        if len(same_z) == 0:
            return None, None
        slices = {sop_to_slice[series_sops[i]] for i in same_z
                  if series_sops[i] in sop_to_slice and sop_to_slice[series_sops[i]] is not None}
        return "z", slices.pop() if len(slices) == 1 else None

    used_sessions = []
    for s, session in enumerate(sessions):
        located = {kind: [[(roi, *locate(roi)) for roi in a["rois"]] for a in session[kind]]
                   for kind in ("contours", "points", "non_nodules")}
        found = sum(1 for kind in located.values() for a in kind for _, how, _ in a if how is not None)
        if sum(len(a) for kind in located.values() for a in kind) and not found:
            continue  # reading session de otra serie
        kept = {}
        for kind in ("contours", "points", "non_nodules"):
            kept[kind] = []
            for a, rois in zip(session[kind], located[kind]):
                rois = [{**roi, "slice": k} for roi, _, k in rois if k is not None]
                if rois:
                    kept[kind].append({**a, "rois": rois})
        used_sessions.append((s, kept))

    readers = np.zeros(shape_zyx, np.uint8)
    flat = readers.reshape(-1)
    small_nodules_zyx = []
    for r, (s, session) in enumerate(used_sessions):
        for a in session["contours"]:
            mask, _ = rasterize_contour_annotation(a, shape_zyx)
            flat[mask] |= np.uint8(1 << r)
        for a in session["points"]:
            roi = a["rois"][0]
            x, y = roi["xy"][0]
            zyx = (roi["slice"], y, x)
            if all(0 <= c < d for c, d in zip(zyx, shape_zyx)):
                small_nodules_zyx.append(zyx)

    seg, count = make_labels(readers, len(used_sessions), small_nodules_zyx, spacing_zyx)

    # Escribir CT y etiqueta con la geometria exacta del OOF del hub
    ct_out = sitk.GetImageFromArray(array_zyx.astype(np.int16))
    ct_out.SetOrigin(origin)
    ct_out.SetSpacing(spacing)
    ct_out.SetDirection(direction)
    sitk.WriteImage(ct_out, str(out_img), True)
    lbl_out = sitk.GetImageFromArray(seg)
    lbl_out.CopyInformation(ct_out)
    sitk.WriteImage(lbl_out, str(out_lbl), True)

    return {"case": case, "patient_id": pid, "series_instance_uid": series_uid,
            "xml_file": xml_file, "shape_zyx": list(shape_zyx),
            "spacing_zyx": [round(float(x), 4) for x in spacing_zyx],
            "in_plane_match": score[0] == 0, "z_span": score[1],
            "num_readers": len(used_sessions), "n_contour_marks": sum(len(s["contours"]) for _, s in used_sessions),
            "n_small_points": len(small_nodules_zyx),
            "vox_label1": int((seg == 1).sum()), "vox_label2": int((seg == 2).sum()),
            "n_nodule_components": int(ndimage.label(seg == 1, structure=STRUCT3D)[1]),
            "issues": issues}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases-file", default="/workspace/scripts/lidc_pilot_cases.txt")
    ap.add_argument("--xml-dir", default="/workspace/LIDC-XML-only")
    ap.add_argument("--raw-dir", default="/workspace/nnUNet_raw/Dataset237_LIDC")
    ap.add_argument("--oof-dir", default="/workspace/hub_lidc/oof")
    ap.add_argument("--dataset-json", default="/workspace/scripts/lidc_dataset_hub.json")
    ap.add_argument("--stats-out", default="/workspace/lidc_build_stats.json")
    args = ap.parse_args()

    raw = Path(args.raw_dir)
    img_dir, lbl_dir = raw / "imagesTr", raw / "labelsTr"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.dataset_json, raw / "dataset.json")

    reads = load_ct_reads(Path(args.xml_dir))
    cases = [line.split("\t") for line in Path(args.cases_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    t0, stats, errors = time.time(), [], []
    for i, (case, fold, pid) in enumerate(cases, 1):
        if (lbl_dir / (case + ".nii.gz")).exists() and (img_dir / (case + "_0000.nii.gz")).exists():
            continue
        try:
            grid = oof_grid(Path(args.oof_dir) / (case + ".nii.gz"))
            st = build_case(case, pid, reads, grid, img_dir / (case + "_0000.nii.gz"),
                            lbl_dir / (case + ".nii.gz"))
            stats.append(st)
            if i % 10 == 0 or i == len(cases):
                print(f"[{i}/{len(cases)}] {case} lab1={st['vox_label1']} lab2={st['vox_label2']} "
                      f"match={st['in_plane_match']} zspan={st['z_span']} issues={len(st['issues'])} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        except Exception as exc:
            errors.append((case, str(exc)))
            print(f"[{i}/{len(cases)}] ERROR {case}: {exc}", flush=True)

    Path(args.stats_out).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"BUILD_DONE casos={len(list(lbl_dir.glob('*.nii.gz')))} nuevos={len(stats)} "
          f"errores={len(errors)} elapsed={time.time()-t0:.0f}s", flush=True)
    if errors:
        print("ERRORS " + repr(errors), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
