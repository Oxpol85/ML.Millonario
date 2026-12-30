"""Append incremental idempotente para Power BI / OneDrive.

Mantiene bi_exports/ml_millonario_incremental.xlsx SIN borrar ni pisar histórico:
- fact_sorteos_historico : añade solo sorteos nuevos de data/historico_baloto.csv
- fact_predicciones_100  : añade solo predicciones (sorteo_objetivo, juego) nuevas
                           desde docs/diagnostico_estandar.json + reports/diagnostico_ml.json
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_HIST = BASE_DIR / "data" / "historico_baloto.csv"
EST_JSON = BASE_DIR / "docs" / "diagnostico_estandar.json"
ML_JSON = BASE_DIR / "reports" / "diagnostico_ml.json"
OUT_XLSX = BASE_DIR / "bi_exports" / "ml_millonario_incremental.xlsx"
BI_DOCS_DIR = BASE_DIR / "docs" / "bi"

HOJA_HIST = "fact_sorteos_historico"
HOJA_PRED = "fact_predicciones_100"


def _asegurar_libro(path: Path):
    if path.exists():
        return load_workbook(path)
    wb = Workbook()
    # Eliminar hoja por defecto al crear nuestras 2 tablas
    wb.remove(wb.active)
    return wb


def _append_df_idempotente(
    wb,
    sheet_name: str,
    df_new: pd.DataFrame,
    key_cols: list[str],
) -> int:
    if df_new.empty:
        return 0

    if sheet_name not in wb.sheetnames:
        ws = wb.create_sheet(title=sheet_name)
        target_cols = list(df_new.columns)
        ws.append(target_cols)
        existentes: set[tuple] = set()
    else:
        ws = wb[sheet_name]
        target_cols = [cell.value for cell in ws[1]]
        idx_keys = [target_cols.index(k) for k in key_cols]
        existentes = set()
        for row in ws.iter_rows(min_row=2, values_only=True):
            if row and any(v is not None for v in row):
                existentes.add(tuple(str(row[i]) for i in idx_keys))

    agregadas = 0
    for rec in df_new.to_dict(orient="records"):
        clave = tuple(str(rec[k]) for k in key_cols)
        if clave in existentes:
            continue
        ws.append([rec.get(c) for c in target_cols])
        existentes.add(clave)
        agregadas += 1
    return agregadas


def _sembrar_desde_csv_si_existe(
    wb,
    sheet_name: str,
    csv_path: Path,
    key_cols: list[str],
) -> int:
    if not csv_path.exists() or not key_cols:
        return 0
    df_csv = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if df_csv.empty or not all(k in df_csv.columns for k in key_cols):
        return 0
    return _append_df_idempotente(wb, sheet_name, df_csv, key_cols=key_cols)


def _construir_df_predicciones() -> pd.DataFrame:
    if not EST_JSON.exists():
        return pd.DataFrame()

    est = json.loads(EST_JSON.read_text(encoding="utf-8"))
    ml = json.loads(ML_JSON.read_text(encoding="utf-8")) if ML_JSON.exists() else {}

    sorteo_base = int(est.get("ultimo_sorteo_base") or ml.get("ultimo_sorteo_base") or 0)
    sorteo_obj = sorteo_base + 1 if sorteo_base else 0
    fecha_base = str(est.get("ultima_fecha_base") or ml.get("fecha_ultimo_sorteo") or "")
    dia_obj = str(ml.get("proximo_dia_objetivo") or "")
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    filas = []
    for juego in ("Baloto", "Revancha"):
        j_est = est.get("juegos", {}).get(juego, {})
        jm = j_est.get("jugada_maestra", {})
        nums = [int(x) for x in jm.get("numeros", [])]
        if not nums:
            continue
        ev = ml.get("juegos", {}).get(juego, {}).get("evaluacion_walk_forward", {})
        campana = j_est.get("estadistica_suma", {}).get("campana_filtro", [82, 137])

        filas.append(
            {
                "sorteo_objetivo": sorteo_obj,
                "juego": juego,
                "sorteo_base": sorteo_base,
                "fecha_base": fecha_base,
                "dia_objetivo": dia_obj,
                "n_sorteos_hist": j_est.get("n_sorteos_historico"),
                "jugada_oficial": "-".join(f"{n:02d}" for n in nums),
                "superbalota": int(jm.get("sb", 0)),
                "sb_alt1": jm.get("sb_alt1"),
                "sb_alt2": jm.get("sb_alt2"),
                "suma": int(jm.get("suma", sum(nums))),
                "campana_min": int(campana[0]),
                "campana_max": int(campana[1]),
                "paridad": str(jm.get("paridad", "")),
                "altos_gt31": int(jm.get("altos", 0)),
                "oos_eval": ev.get("sorteos_evaluados"),
                "oos_top5": ev.get("promedio_aciertos_top5"),
                "oos_top10": ev.get("promedio_aciertos_top10"),
                "oos_brier": ev.get("brier_score"),
                "oos_sb_top3_pct": ev.get("tasa_sb_top3_pct"),
                "registrado_en": ts,
            }
        )
    return pd.DataFrame(filas)


def _exportar_hoja_csv(wb, sheet_name: str, out_csv: Path) -> int:
    if sheet_name not in wb.sheetnames:
        return 0
    ws = wb[sheet_name]
    filas = 0
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if not row or all(v is None for v in row):
                continue
            writer.writerow(["" if v is None else v for v in row])
            if i > 0:
                filas += 1
    return filas


def main() -> None:
    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb = _asegurar_libro(OUT_XLSX)

    df_hist = pd.read_csv(CSV_HIST) if CSV_HIST.exists() else pd.DataFrame()
    candidatos = ("sorteo", "numero_sorteo", "nro_sorteo", "concurso", "id_sorteo", "sorteo_id", "id")
    cols_lower = {str(c).strip().lower(): c for c in df_hist.columns}
    hist_keys = [cols_lower[k] for k in candidatos if k in cols_lower][:1]
    if not hist_keys and "fecha" in cols_lower:
        hist_keys = [cols_lower["fecha"]]
        if "juego" in cols_lower:
            hist_keys.append(cols_lower["juego"])
    elif not hist_keys and len(df_hist.columns) > 0:
        hist_keys = [df_hist.columns[0]]
    print(f"Clave detectada para {HOJA_HIST}: {hist_keys}")
    _sembrar_desde_csv_si_existe(wb, HOJA_HIST, BI_DOCS_DIR / f"{HOJA_HIST}.csv", hist_keys)
    n_hist_add = _append_df_idempotente(wb, HOJA_HIST, df_hist, key_cols=hist_keys)

    _sembrar_desde_csv_si_existe(wb, HOJA_PRED, BI_DOCS_DIR / f"{HOJA_PRED}.csv", ["sorteo_objetivo", "juego"])
    df_pred = _construir_df_predicciones()
    n_pred_add = _append_df_idempotente(
        wb, HOJA_PRED, df_pred, key_cols=["sorteo_objetivo", "juego"]
    )

    wb.save(OUT_XLSX)
    BI_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    n_csv_hist = _exportar_hoja_csv(wb, HOJA_HIST, BI_DOCS_DIR / f"{HOJA_HIST}.csv")
    n_csv_pred = _exportar_hoja_csv(wb, HOJA_PRED, BI_DOCS_DIR / f"{HOJA_PRED}.csv")
    print(
        f"OK [CSV BI]: docs/bi/ | "
        f"{HOJA_HIST}.csv={n_csv_hist} filas | "
        f"{HOJA_PRED}.csv={n_csv_pred} filas"
    )
    print(
        f"OK [INCREMENTAL]: {OUT_XLSX.name} | "
        f"+{n_hist_add} sorteos en {HOJA_HIST} | "
        f"+{n_pred_add} predicciones en {HOJA_PRED}"
    )


if __name__ == "__main__":
    main()
