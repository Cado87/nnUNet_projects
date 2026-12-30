# nnU-Net projects — estado y notas de retoma

Proyecto independiente para nnU-Net, **separado** de `C:\Users\adric\Desktop\Projects\Monai_projects` (MONAI).

## Estado al 30/12/2026

- **Sin Pods activos ni network volumes en Runpod.** Todos los Pods creados fueron terminados (`list-pods` vacío); el disco del contenedor se borra al terminar, así que **no queda nada facturándose**.
- **Fase 0 y Fase 1 del piloto LIDC-IDRI completadas**: 150 casos OOF del hub + etiquetas reconstruidas + QC exacto + métricas lesion-wise + figuras, todo bajado a esta carpeta (ver sección «Piloto LIDC-IDRI»).
- **No hay dataset completo, pesos ni imágenes `.nii.gz` en este equipo** salvo las 150 predicciones OOF del hub en `hub_oof/oof/`; el resto de artefactos son métricas, JSON y figuras.
- **Decisión del usuario:** no usar almacenamiento persistente (network volume) para no pagar cuando el Pod está apagado. Todo se hace en el disco efímero del contenedor y se cierra al terminar.

## Resultados obtenidos (MSD Task09_Spleen, 41 casos etiquetados + 20 test)

| Modelo | Evaluación | Dice |
|---|---|---|
| MONAI 3D UNet (`Monai_projects\Spleen segmentation\best_metric_model.pth`) | `data_dicts[:10]` de `imagesTr` (in-sample) | **0.9066** |
| nnU-Net hub `MIC-DKFZ/nnUNet_msd-spleen`, variante `nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres` | mismos 10 casos `imagesTr`, Dice 3D completo | **0.9799** (por caso 0.9732–0.9854; Dice de corte central 0.9819–0.9917) |

La ficha oficial del modelo hub reporta **CV Dice 0.9707** (5 folds, `fold_all`). Ambos números de la tabla son *in-sample*: los 10 casos pertenecen a `imagesTr` y el modelo `fold_all` se entrenó con los 41 casos. Para comparar generalización de forma estricta hace falta evaluación *out-of-fold* con nnU-Net entrenado en 5 folds.

## Piloto LIDC-IDRI (Fase 0 + Fase 1 completadas, 30/12/2026)

Plan: `C:\Users\adric\.opencode\plan\piloto_nodulos_pulmonares.md`. Prototipo de investigación con datos públicos anonimizados, **no apto para uso clínico diagnóstico**.

- **Fuente:** TCIA LIDC-IDRI (DICOM vía NBIA v1 + `LIDC-XML-only.zip`), 150 casos = 30 por fold de `Dataset237_LIDC/splits_final.json`, para disponer de OOF oficial por caso.
- **Baseline:** `MIC-DKFZ/nnUNet_lidc-idri`, `nnUNetTrainerDiceCELoss_noSmooth__nnUNetResEncUNetLPlans__3d_fullres`, `fold_all` (CV Dice oficial 0.6004). Se descargaron las 150 predicciones OOF y los 5 `summary.json` (`hub_oof/`, `results/baseline_hub_oof_summary_150.json`): Dice medio por caso **0.6888**, mediana **0.8242**, Dice global de voxeles **0.7393** (TP 248509 / FP 99453 / FN 75797).
- **Reconstrucción de etiquetas:** 152 series DICOM (21 GB) + XML, regla exacta de `Dataset237_LIDC.py` (`0` fondo, `1` nódulo ≥3 mm marcado por ≥2/4 radiólogos, `2` ignore). Geometría tomada de la cuadricula del OOF del hub.
- **QC (`results/lidc_pilot/qc_report.json`):** 150/150 formas y affine correctos (`affine_maxdiff = 0.0`), **150/150 coincidencia exacta del nº de voxeles de referencia** (324306) y **diferencia de Dice = 0.0000** frente a los `summary.json` del hub. 358 nódulos GT, `ignore` medio 0.0035 %.

**Métricas lesion-wise del hub (`results/lidc_pilot/metrics_hub_oof.json`):**

| Métrica | Valor |
|---|---|
| Lesiones GT / detectadas (TP / FN / FP) | 358 / 315 / 43 / 228 |
| Sensibilidad por lesión | **0.8799** |
| Sensibilidad por paciente | **0.9783** (225/230 con GT) |
| FP por TC | **1.52** |
| Sensibilidad ≤6 / 6–10 / >10 mm | **0.8030** (106/132) / **0.9083** (109/120) / **0.9434** (100/106) |
| Dice medio sobre voxeles válidos | **0.6971** |
| Bland–Altman de volumen (315 pares) | sesgo −95.5 mm³ (−9.96 %), LoA [−912.7, 721.8] mm³, error absoluto relativo mediano 17.2 % |

**Artefactos locales:**
- `hub_oof/oof/*.nii.gz` (150 OOF) y `hub_oof/fold_*_summary.json`.
- `results/baseline_hub_oof_summary_150.json` y `results/lidc_pilot/` (`qc_report.json`, `metrics_hub_oof.json`, `metrics_hub_oof_lesions.csv`, `lidc_build_stats.json` y logs).
- `figures/lidc_pilot/qc/` (12 figuras + 3 láminas, CT/GT/OOF/superposición) y `figures/lidc_pilot/viz/` (12 figuras + 3 láminas de 4 paneles).
- `scripts/lidc_pilot_cases.txt` (lista fuente de verdad de los 150 casos), `scripts/lidc_splits_final.json`, `scripts/lidc_dataset_hub.json` y los scripts `select_lidc_cases.py`, `download_lidc_subset.py`, `build_lidc_nnunet.py`, `qc_lidc_dataset.py`, `evaluate_nodules.py`, `make_nodule_figures.py`.

**Pod usado (terminado):** `loevil79natcnp`, `NVIDIA A40` `SECURE` `EU-SE-1`, 100 GB efímero, 0.59 $/h, imagen `runpod/pytorch:3.1.1-cu1320-torch2150-ubuntu2404`, ~84 min ≈ **0.83 USD**. Sin network volume. Un Pod anterior (`gjlwiqyylt4hc5`, `US-MO-1`) desapareció antes de bajar sus datos; los OOF ya estaban en local y se re-descargaron los DICOM.

## Reproducir la prueba en un Pod nuevo

Configuración usada: `NVIDIA A40` (48 GB), `SECURE`, `CA-MTL-1` o `EU-SE-1`, **0.59 $/h**, imagen `runpod/pytorch:3.1.1-cu1320-torch2150-ubuntu2404`, `minCudaVersion: "13.0"`, 50 GB disco de contenedor, sin mounts. **Verificar stock y precio en vivo antes de crear** (la RTX 4090, 0.89 $/h SECURE, estaba agotada el 23/12). Pedir siempre `go` explícito antes de crear un Pod.

```bash
pip install -U nnunetv2
wget -c -O /workspace/Task09_Spleen.tar https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar
tar -xf /workspace/Task09_Spleen.tar -C /workspace

# Los mismos 10 casos que MONAI: sorted(glob("imagesTr/*.nii.gz"))[:10]
python -c 'import glob,os; a=sorted(glob.glob("/workspace/Task09_Spleen/imagesTr/*.nii.gz"))[:10]; os.makedirs("/workspace/eval_in",exist_ok=True); [os.symlink(p,os.path.join("/workspace/eval_in",os.path.basename(p))) for p in a]'

mkdir -p /workspace/eval_out
nnUNetv2_hub predict msd-spleen -i /workspace/eval_in -o /workspace/eval_out
```

Dice 3D por caso (nibabel + numpy, `2*inter/(pred_vox+gt_vox)`, mismas forma y affine):

```python
import glob, os, nibabel as nib, numpy as np
dices = []
for p in sorted(glob.glob("/workspace/eval_out/*.nii.gz")):
    n = os.path.basename(p)
    a = nib.load(p).get_fdata() > 0
    b = nib.load("/workspace/Task09_Spleen/labelsTr/" + n).get_fdata() > 0
    dices.append(2 * np.logical_and(a, b).sum() / (a.sum() + b.sum()))
print("MEAN DICE", np.mean(dices))
```

## Notas operativas de Runpod

- Conexión vía MCP remoto `https://mcp.runpod.io/` configurada en `C:\Users\adric\.config\opencode\opencode.jsonc`.
- `EU-SE-1` dio un host con GPU en estado «GPU requires reset» (`error creating container: nvidia-smi: parsing output of line 8: failed to parse ([GPU requires reset])`); `CA-MTL-1` funcionó correctamente.
- **Actualizar `ports` con `update-pod` reinicia el contenedor y borra el disco efímero.** Si se necesita servir archivos, hacerlo al final o usar otro mecanismo de transferencia.
- Los Pods tardan ~1–3 min en aceptar `exec-pod` tras `create-pod` (409 «Pod container is starting»): reintentar.
- La transferencia de las figuras se hizo con un servidor HTTP temporal en el puerto 8080 y ruta aleatoria; la URL proxy quedó inactiva al terminar el Pod.

## Próximos pasos posibles

1. **Fase 2/3 del piloto LIDC**: entrenar nnU-Net sobre los 150 casos (o sobre el subset por fold) con `nnUNetTrainerDiceCELoss_noSmooth__nnUNetResEncUNetLPlans__3d_fullres` y comparar OOF contra el hub con `evaluate_nodules.py` (sensibilidad por lesión/tamaño, FP/TC, Bland–Altman, tiempo de duplicación).
2. **Entrenar nnU-Net desde cero** sobre Task09_Spleen: convertir MSD (`nnUNetv2_convert_MSD_dataset`), `nnUNetv2_plan_and_preprocess -d 009 --verify_dataset_integrity` y `nnUNetv2_train 009 3d_fullres 0` (1 fold primero; 5 folds para CV).
3. **Comparación justa out-of-fold** frente a MONAI sobre los mismos casos no vistos.
4. **Guardar localmente** dataset / máscaras / checkpoints si se quiere evitar repetir inferencia en cada sesión (decisión pendiente del usuario, ya que implica almacenamiento).
5. Otros datasets: `Task03_Liver` (CT multiclase), `Task04_Hippocampus` (RM).

## Convención para sesiones futuras

- **Guardar siempre el código en `scripts/` de esta carpeta** antes o justo después de ejecutarlo en un Pod; no dejar scripts solo en `/tmp` del contenedor (se borran al terminar).
- Si se generan máscaras, métricas o figuras nuevas, **bajarlas a esta carpeta** antes de terminar el Pod.
- Mantener este `README.md` actualizado con estado, resultados y próximos pasos.

### Scripts disponibles

- `scripts/run_spleen_eval.sh` — descarga de Task09_Spleen, selección de los 10 casos e inferencia con `nnUNetv2_hub predict msd-spleen` (ejecutar dentro del Pod).
- `scripts/compute_dice.py` — Dice 3D por caso y media frente a `labelsTr`.
- `scripts/make_comparison_figures.py` — 10 figuras de 4 paneles + 2 láminas de 5 casos en `/workspace/viz`.
- `scripts/select_lidc_cases.py` — selecciona 30 casos por fold y escribe `lidc_pilot_cases.txt`.
- `scripts/download_lidc_subset.py` — descarga NBIA v1 (152 series), `LIDC-XML-only.zip` y OOF/summary del hub.
- `scripts/build_lidc_nnunet.py` — reconstruye `imagesTr`/`labelsTr` con la regla oficial de `Dataset237_LIDC` y la geometría del OOF.
- `scripts/qc_lidc_dataset.py` — QC affine/forma/voxeles de referencia/Dice ignore-aware vs hub + 12 figuras.
- `scripts/evaluate_nodules.py` — sensibilidad lesion-wise por tamaño, FP/TC y Bland–Altman de volumen.
- `scripts/make_nodule_figures.py` — figuras de 4 paneles CT/GT/predicción/superposición.

## Cómo retomar

En una sesión nueva, abrir esta carpeta (`C:\Users\adric\Desktop\Projects\nnUNet_projects`) y decir **«retoma las pruebas de nnU-Net siguiendo README.md»** o **«continúa el piloto LIDC con Fase 2»**: este archivo, `scripts/` y `results/` contienen el estado, el código y los resultados. El historial de conversación anterior solo está disponible en la sesión actual; fuera de ella, la fuente de verdad es este documento.
