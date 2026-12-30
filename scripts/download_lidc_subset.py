"""Descarga dentro del Pod el subconjunto piloto de LIDC-IDRI y el baseline OOF del hub.

No guarda nada en el PC local: todo va a /workspace y se borra al terminar el Pod.
 - XML: LIDC-XML-only.zip de cancerimagingarchive.net (anotaciones de los 4 lectores).
 - DICOM: API v1 de NBIA (getSeries + getImage) por SeriesInstanceUID, guardado en
   layout 'Classic Directory Name' que espera pylidc / Dataset237_LIDC.py.
 - Mascaras OOF oficiales: MIC-DKFZ/nnUNet_lidc-idri, fold correspondiente a cada caso,
   mas los 5 summary.json para validar las etiquetas reconstruidas.

Uso dentro del Pod:
    nohup python download_lidc_subset.py > /workspace/lidc_download.log 2>&1 &
"""

import argparse
import configparser
import concurrent.futures as cf
import json
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import requests

NBIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
XML_ZIP_URL = "https://cancerimagingarchive.net/wp-content/uploads/LIDC-XML-only.zip"
HF_REPO = "MIC-DKFZ/nnUNet_lidc-idri"
HF_PREFIX = "Dataset237_LIDC/nnUNetTrainerDiceCELoss_noSmooth__nnUNetResEncUNetLPlans__3d_fullres"
NS = "{http://www.nih.gov}"


def log(msg):
    print(msg, flush=True)


def write_pylidcrc(dicom_root: Path):
    rc = Path.home() / ".pylidcrc"
    cfg = configparser.ConfigParser()
    cfg["dicom"] = {"path": str(dicom_root), "warn": "False"}
    with rc.open("w", encoding="utf-8") as f:
        cfg.write(f)


def load_cases(cases_file: Path):
    return [(c, int(f), pid) for c, f, pid in
            (line.split("\t") for line in cases_file.read_text(encoding="utf-8").splitlines() if line.strip())]


def prepare_xml(xml_zip: Path, xml_dir: Path):
    if not xml_zip.exists() or xml_zip.stat().st_size < 1000000:
        subprocess.run(["wget", "-c", "-q", "-O", str(xml_zip), XML_ZIP_URL], check=True)
    if not (xml_dir / "tcia-lidc-xml").exists():
        xml_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(xml_zip) as zf:
            zf.extractall(xml_dir)
    import pylidc as pl
    uid_to_pid = {s.series_instance_uid: s.patient_id for s in pl.query(pl.Scan).all()}
    series_by_patient = {}
    for f in sorted((xml_dir / "tcia-lidc-xml").glob("**/*.xml")):
        try:
            root = ET.parse(f).getroot()
        except ET.ParseError:
            continue
        if root.tag != NS + "LidcReadMessage":
            continue
        uid = root.find(NS + "ResponseHeader").find(NS + "SeriesInstanceUid").text.strip()
        pid = uid_to_pid.get(uid)
        if pid:
            series_by_patient.setdefault(pid, set()).add(uid)
    # Correccion TCIA 2012-03-09 para LIDC-IDRI-0101
    corr = xml_dir / "161-resubmitted-correction-3-9-12.xml"
    if corr.exists():
        uid = ET.parse(corr).getroot().find(NS + "ResponseHeader").find(NS + "SeriesInstanceUid").text.strip()
        series_by_patient.setdefault("LIDC-IDRI-0101", set()).add(uid)
    return series_by_patient


def get_json(url: str, timeout: int = 60):
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()


def download_hub_oof(cases, hub_dir: Path):
    from huggingface_hub import hf_hub_download
    oof_dir = hub_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    for fold in range(5):
        src = f"{HF_PREFIX}/fold_{fold}/validation/summary.json"
        dst = hub_dir / HF_PREFIX / f"fold_{fold}" / "validation" / "summary.json"
        if not dst.exists():
            hf_hub_download(repo_id=HF_REPO, repo_type="model", filename=src, local_dir=str(hub_dir))
    for idx, (case, fold, pid) in enumerate(cases, 1):
        dst = oof_dir / (case + ".nii.gz")
        if not dst.exists():
            src = f"{HF_PREFIX}/fold_{fold}/validation/{case}.nii.gz"
            got = hf_hub_download(repo_id=HF_REPO, repo_type="model", filename=src, local_dir=str(hub_dir))
            shutil.copyfile(got, dst)
        if idx % 30 == 0:
            log(f"OOF hub: {idx}/{len(cases)}")
    log(f"OOF hub completado: {len(list(oof_dir.glob('*.nii.gz')))} archivos")


def download_series(job):
    pid, series_uid, dicom_root, zip_dir = job
    try:
        info = get_json(f"{NBIA}/getSeries?SeriesInstanceUID={series_uid}&format=json")
        if not info:
            return pid, series_uid, "ERROR: sin metadatos"
        study_uid = info[0]["StudyInstanceUID"]
        dest = dicom_root / pid / study_uid / series_uid
        if dest.exists() and any(dest.glob("*.dcm")):
            return pid, series_uid, "cached"
        dest.mkdir(parents=True, exist_ok=True)
        zip_path = zip_dir / (series_uid + ".zip")
        if not zip_path.exists() or zip_path.stat().st_size < 10000:
            cmd = ["wget", "-c", "-q", "--timeout=60", "--tries=4", "-O", str(zip_path),
                   f"{NBIA}/getImage?SeriesInstanceUID={series_uid}"]
            subprocess.run(cmd, check=True)
        with zipfile.ZipFile(zip_path) as zf:
            for entry in zf.infolist():
                if entry.is_dir() or not entry.filename.lower().endswith(".dcm"):
                    continue
                target = dest / Path(entry.filename).name
                if not target.exists():
                    with zf.open(entry) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        return pid, series_uid, "downloaded"
    except Exception as exc:
        return pid, series_uid, f"ERROR: {exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases-file", default="/workspace/scripts/lidc_pilot_cases.txt")
    ap.add_argument("--dicom-root", default="/workspace/LIDC-IDRI")
    ap.add_argument("--xml-dir", default="/workspace/LIDC-XML-only")
    ap.add_argument("--hub-dir", default="/workspace/hub_lidc")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-oof", action="store_true")
    args = ap.parse_args()

    dicom_root, xml_dir, hub_dir = Path(args.dicom_root), Path(args.xml_dir), Path(args.hub_dir)
    dicom_root.mkdir(parents=True, exist_ok=True)
    zip_dir = dicom_root / ".zips"
    zip_dir.mkdir(exist_ok=True)
    write_pylidcrc(dicom_root)

    cases = load_cases(Path(args.cases_file))
    log(f"Casos piloto: {len(cases)}")
    if not args.skip_oof:
        download_hub_oof(cases, hub_dir)

    t0 = time.time()
    series_by_patient = prepare_xml(Path("/workspace/LIDC-XML-only.zip"), xml_dir)
    jobs = []
    for case, fold, pid in cases:
        uids = sorted(series_by_patient.get(pid, ()))
        if not uids:
            log(f"SIN XML: {pid}")
            continue
        for uid in uids:
            jobs.append((pid, uid, dicom_root, zip_dir))
    log(f"Series a descargar: {len(jobs)} (XML listo en {time.time()-t0:.0f}s)")

    ok, failed = 0, []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (pid, uid, status) in enumerate(pool.map(download_series, jobs), 1):
            if status.startswith("ERROR"):
                failed.append((pid, uid, status))
                log(f"[{i}/{len(jobs)}] {status}")
            elif status == "downloaded" or i % 20 == 0 or i == len(jobs):
                ok += 1
                log(f"[{i}/{len(jobs)}] {pid} {uid[:24]}... {status} ({time.time()-t0:.0f}s)")
    log(f"DICOM_DONE ok={ok}/{len(jobs)} failed={len(failed)} elapsed={time.time()-t0:.0f}s")
    if failed:
        log("FAILED " + repr(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
