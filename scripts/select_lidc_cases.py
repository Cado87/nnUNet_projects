"""Fija el subconjunto piloto de 150 casos de LIDC-IDRI (30 por fold).

Usa los splits oficiales de Dataset237_LIDC (MIC-DKFZ/nnUNet_lidc-idri) para que
cada caso seleccionado tenga una prediccion out-of-fold publicada en el hub.
Escribe scripts/lidc_pilot_cases.txt con formato: caso\tfold\tPatientID
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "lidc_splits_final.json"
OUT = ROOT / "lidc_pilot_cases.txt"
PER_FOLD = 30


def to_patient_id(case: str) -> str:
    # lidc_0001a -> LIDC-IDRI-0001
    digits = case.split("_")[1][:4]
    return f"LIDC-IDRI-{digits}"


def main() -> None:
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    assert len(splits) == 5, f"Se esperaban 5 folds, hay {len(splits)}"

    selected = []
    seen = set()
    for fold, split in enumerate(splits):
        cases = sorted(split["val"])[:PER_FOLD]
        for case in cases:
            assert case not in seen, f"Caso repetido entre folds: {case}"
            seen.add(case)
            selected.append((case, fold, to_patient_id(case)))

    assert len(selected) == 5 * PER_FOLD
    OUT.write_text(
        "\n".join(f"{case}\t{fold}\t{pid}" for case, fold, pid in selected) + "\n",
        encoding="utf-8",
    )
    print(f"Casos piloto: {len(selected)} ({PER_FOLD} por fold)")
    print(f"Pacientes TCIA distintos: {len({pid for _, _, pid in selected})}")
    print(f"Escrito en: {OUT}")
    print("Primeros 5:", selected[:5])


if __name__ == "__main__":
    main()
