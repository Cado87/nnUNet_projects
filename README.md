# nnU-Net projects — estado y notas de retoma

Proyecto independiente para nnU-Net, **separado** de `C:\Users\adric\Desktop\Projects\Monai_projects` (MONAI).

## Estado al 24/12/2026

- **Sin Pods activos ni network volumes en Runpod.** Todos los Pods creados fueron terminados; el disco del contenedor se borra al terminar, así que **no queda nada facturándose**.
- **No hay dataset, pesos ni predicciones `.nii.gz` en este equipo.** Solo las figuras de comparación en `segmentation_comparison/` (2 láminas `sheet_1.jpg` / `sheet_2.jpg` + 10 imágenes `spleen_<id>.jpg`, una por caso, con 4 paneles: CT, etiqueta GT, predicción nnU-Net, superposición).
- **Decisión del usuario:** no usar almacenamiento persistente (network volume) para no pagar cuando el Pod está apagado. Todo se hace en el disco efímero del contenedor y se cierra al terminar.

## Resultados obtenidos (MSD Task09_Spleen, 41 casos etiquetados + 20 test)

| Modelo | Evaluación | Dice |
|---|---|---|
| MONAI 3D UNet (`Monai_projects\Spleen segmentation\best_metric_model.pth`) | `data_dicts[:10]` de `imagesTr` (in-sample) | **0.9066** |
| nnU-Net hub `MIC-DKFZ/nnUNet_msd-spleen`, variante `nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres` | mismos 10 casos `imagesTr`, Dice 3D completo | **0.9799** (por caso 0.9732–0.9854; Dice de corte central 0.9819–0.9917) |

La ficha oficial del modelo hub reporta **CV Dice 0.9707** (5 folds, `fold_all`). Ambos números de la tabla son *in-sample*: los 10 casos pertenecen a `imagesTr` y el modelo `fold_all` se entrenó con los 41 casos. Para comparar generalización de forma estricta hace falta evaluación *out-of-fold* con nnU-Net entrenado en 5 folds.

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

1. **Entrenar nnU-Net desde cero** sobre Task09_Spleen: convertir MSD (`nnUNetv2_convert_MSD_dataset`), `nnUNetv2_plan_and_preprocess -d 009 --verify_dataset_integrity` y `nnUNetv2_train 009 3d_fullres 0` (1 fold primero; 5 folds para CV).
2. **Comparación justa out-of-fold** frente a MONAI sobre los mismos casos no vistos.
3. **Guardar localmente** dataset / máscaras / checkpoints si se quiere evitar repetir inferencia en cada sesión (decisión pendiente del usuario, ya que implica almacenamiento).
4. Otros datasets: `Task03_Liver` (CT multiclase), `Task04_Hippocampus` (RM).

## Convención para sesiones futuras

- **Guardar siempre el código en `scripts/` de esta carpeta** antes o justo después de ejecutarlo en un Pod; no dejar scripts solo en `/tmp` del contenedor (se borran al terminar).
- Si se generan máscaras, métricas o figuras nuevas, **bajarlas a esta carpeta** antes de terminar el Pod.
- Mantener este `README.md` actualizado con estado, resultados y próximos pasos.

### Scripts disponibles

- `scripts/run_spleen_eval.sh` — descarga de Task09_Spleen, selección de los 10 casos e inferencia con `nnUNetv2_hub predict msd-spleen` (ejecutar dentro del Pod).
- `scripts/compute_dice.py` — Dice 3D por caso y media frente a `labelsTr`.
- `scripts/make_comparison_figures.py` — 10 figuras de 4 paneles + 2 láminas de 5 casos en `/workspace/viz`.

## Cómo retomar

En una sesión nueva, abrir esta carpeta (`C:\Users\adric\Desktop\Projects\nnUNet_projects`) y decir **«retoma las pruebas de nnU-Net siguiendo README.md»**: este archivo y `scripts/` contienen el estado, el código y los resultados. El historial de conversación anterior solo está disponible en la sesión actual; fuera de ella, la fuente de verdad es este documento.
