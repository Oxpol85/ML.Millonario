from __future__ import annotations

from datetime import datetime
import math
import os
from pathlib import Path
import re

import pandas as pd
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

OUT_DIR = Path(__file__).resolve().parent
SRC_XLSX = OUT_DIR / "ml_millonario_modelo_bi.xlsx"
DST_XLSX = OUT_DIR / "ml_millonario_estrella.xlsx"


def es_primo(n: int) -> int:
    if n < 2:
        return 0
    for i in range(2, int(math.isqrt(n)) + 1):
        if n % i == 0:
            return 0
    return 1


def inferir_juego(df: pd.DataFrame, hoja: str) -> pd.Series:
    textos = (
        df["archivo_origen"].astype(str) if "archivo_origen" in df.columns else ""
    )
    if isinstance(textos, str):
        base = f"{hoja} {textos}".lower()
        val = "Revancha" if "revan" in base else ("Baloto" if "balot" in base else "Ambos")
        return pd.Series([val] * len(df), index=df.index)
    out = []
    for t in textos:
        base = f"{hoja} {t}".lower()
        out.append("Revancha" if "revan" in base else ("Baloto" if "balot" in base else "Ambos"))
    return pd.Series(out, index=df.index)


def despivotar_historico(df_hist: pd.DataFrame) -> pd.DataFrame:
    cols_id = [
        c for c in ["Sorteo_Estimado", "Fecha", "Dia_Semana", "Posicion_Semana", "Esquema_Semanal"]
        if c in df_hist.columns
    ]
    bal_cols = [
        c for c in df_hist.columns
        if re.search(r"baloto[_\s]*([1-5])$", str(c), re.I)
        and "super" not in str(c).lower()
    ]
    rev_cols = [
        c for c in df_hist.columns
        if re.search(r"revancha[_\s]*([1-5])$", str(c), re.I)
        and "super" not in str(c).lower()
    ]
    sb_bal = next(
        (c for c in df_hist.columns if re.search(r"(super|sb)", str(c), re.I) and "revan" not in str(c).lower()),
        None,
    )
    sb_rev = next(
        (c for c in df_hist.columns if re.search(r"(super|sb)", str(c), re.I) and "revan" in str(c).lower()),
        None,
    )

    bloques = []
    for juego, cols, sb_col in [("Baloto", bal_cols, sb_bal), ("Revancha", rev_cols, sb_rev)]:
        if not cols:
            continue
        extra = [sb_col] if sb_col else []
        sub = df_hist[cols_id + extra + cols].copy()
        if sb_col:
            sub = sub.rename(columns={sb_col: "superbalota"})
        else:
            sub["superbalota"] = pd.NA
        largo = sub.melt(
            id_vars=cols_id + ["superbalota"],
            value_vars=cols,
            var_name="col_origen",
            value_name="balota",
        )
        largo["balota"] = pd.to_numeric(largo["balota"], errors="coerce")
        largo = largo.dropna(subset=["balota"]).copy()
        largo["balota"] = largo["balota"].astype(int)
        largo["posicion"] = largo["col_origen"].str.extract(r"([1-5])$").astype(int)
        largo["juego"] = juego
        largo["decena"] = (largo["balota"] // 10) * 10
        largo["es_par"] = (largo["balota"] % 2 == 0).astype(int)
        largo["es_primo"] = largo["balota"].map(es_primo)
        largo["mayor_31"] = (largo["balota"] > 31).astype(int)
        largo = largo.drop(columns=["col_origen"])
        bloques.append(largo)

    if not bloques:
        return pd.DataFrame()
    return pd.concat(bloques, ignore_index=True)


def concat_grupo(items: list[tuple[str, pd.DataFrame]], con_juego: bool = False) -> pd.DataFrame:
    if not items:
        return pd.DataFrame()
    partes = []
    for hoja, df in items:
        d = df.copy()
        if "hoja_origen" not in d.columns:
            d.insert(0, "hoja_origen", hoja)
        if con_juego and "juego" not in d.columns:
            d.insert(1, "juego", inferir_juego(d, hoja))
        partes.append(d)
    return pd.concat(partes, ignore_index=True, sort=False)


def main() -> None:
    if not SRC_XLSX.exists():
        raise SystemExit(f"No existe {SRC_XLSX}. Ejecuta primero exportar_modelo_bi.py")

    todas = pd.read_excel(SRC_XLSX, sheet_name=None, engine="openpyxl")
    salida: dict[str, pd.DataFrame] = {}

    # 1) Tablas núcleo que pasan intactas
    directas = [
        ("archivo_informes", "archivo_informes"),
        ("seguimiento_sorteos", "seguimiento_sorteos"),
        ("historico_baloto", "historico_baloto"),
        ("auditoria_dif_csv_mysql", "auditoria_dif_csv"),
        ("fact_bolas_pred", "fact_bolas_pred"),
        ("fact_sorteo_real_seg", "fact_sorteo_real_seg"),
        ("fact_bolas_reales_seg", "fact_bolas_reales_seg"),
        ("fact_bolas_maestras", "fact_bolas_maestras"),
        ("dim_balotas", "dim_balotas"),
        ("dim_superbalotas", "dim_superbalotas"),
        ("dim_estrategias", "dim_estrategias"),
        ("dim_calendario", "dim_calendario"),
        ("json_kv_completo", "fact_metricas_ml_kv"),
        ("json_listas_valores", "fact_metricas_ml_list"),
        ("meta_control_ejecucion", "meta_control_origen"),
        ("meta_inventario_archivos", "meta_inventario"),
    ]
    for orig, dest in directas:
        if orig in todas and len(todas[orig]) > 0:
            salida[dest] = todas[orig].copy()

    # 2) Desglose bola por bola del histórico completo
    if "historico_baloto" in todas:
        df_hb = despivotar_historico(todas["historico_baloto"])
        if len(df_hb) > 0:
            salida["fact_historico_bolas"] = df_hb

    # 3) Consolidar grupos fragmentados por firma de columnas
    csv_jug = []
    audit_bal, audit_sb, audit_fb = [], [], []
    comp_bal, comp_sb, rf_imp = [], [], []
    exp_pos, exp_cand, exp_sb, univ_3d = [], [], [], []
    sug_ml = []

    for hoja, df in todas.items():
        cols = set(str(c) for c in df.columns)
        if hoja.startswith("csv_jugadas_"):
            csv_jug.append((hoja, df))
        elif hoja.startswith("j_auditoria_prof_juegos_") and "frec_abs" in cols:
            if len(df) >= 40:
                audit_bal.append((hoja, df))
            else:
                audit_sb.append((hoja, df))
        elif hoja == "j_auditoria_prof_bitacora_feedb":
            audit_fb.append((hoja, df))
        elif hoja.startswith("j_comparativa_rf_") and "importancia_pct" in cols:
            rf_imp.append((hoja, df))
        elif hoja.startswith("j_comparativa_rf_") and "top5_wf" in cols:
            comp_bal.append((hoja, df))
        elif hoja.startswith("j_comparativa_rf_") and "top1_pct" in cols:
            comp_sb.append((hoja, df))
        elif {"posicion_num", "numero_fijado"}.issubset(cols):
            exp_pos.append((hoja, df))
        elif "afinidad_posicional" in cols:
            exp_cand.append((hoja, df))
        elif {"justificacion", "prob_mlp_bal"}.issubset(cols):
            exp_sb.append((hoja, df))
        elif {"balota", "z_prob_mlp", "score_total"}.issubset(cols):
            univ_3d.append((hoja, df))
        elif hoja.startswith("j_diagnostico_ml_juegos_") and "estrategia" in cols:
            sug_ml.append((hoja, df))

    grupos = [
        ("fact_csv_jugadas", csv_jug, False),
        ("dim_audit_balotas", audit_bal, True),
        ("dim_audit_sb", audit_sb, True),
        ("fact_audit_feedback", audit_fb, False),
        ("fact_comp_modelos_bal", comp_bal, True),
        ("fact_comp_modelos_sb", comp_sb, True),
        ("fact_rf_importancia", rf_imp, True),
        ("fact_expedientes_pos", exp_pos, False),
        ("fact_expedientes_cand", exp_cand, False),
        ("fact_expediente_sb", exp_sb, False),
        ("fact_universo_3d", univ_3d, False),
        ("fact_jugadas_sug_ml", sug_ml, True),
    ]
    for dest, items, con_j in grupos:
        df_g = concat_grupo(items, con_juego=con_j)
        if len(df_g) > 0:
            salida[dest] = df_g

    for orig, dest in [
        ("j_resultados_aud_resumen_global", "fact_audit_resumen"),
        ("j_resultados_aud_maestra", "fact_audit_maestra"),
        ("j_resultados_aud_estrategias", "fact_audit_estrategias"),
    ]:
        if orig in todas and len(todas[orig]) > 0:
            salida[dest] = todas[orig].copy()

    # 4) Diccionario compacto de la versión estrella
    dicc = pd.DataFrame([
        {
            "hoja": h,
            "tabla_excel": f"tbl_{h}",
            "filas": len(d),
            "columnas": d.shape[1],
            "generado_en": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        for h, d in salida.items()
    ])
    final = {"meta_diccionario_estrella": dicc}
    final.update(salida)

    # 5) Escritura atómica con Tablas Excel limpias
    tmp = DST_XLSX.with_suffix(".tmp.xlsx")
    with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
        for hoja, df in final.items():
            hoja_ok = hoja[:31]
            df.to_excel(writer, sheet_name=hoja_ok, index=False)
            ws = writer.sheets[hoja_ok]
            ws.freeze_panes = "A2"
            n_r, n_c = df.shape
            if n_r >= 1 and n_c >= 1:
                ref = f"A1:{get_column_letter(n_c)}{n_r + 1}"
                tab = Table(displayName=f"tbl_{hoja_ok}", ref=ref)
                tab.tableStyleInfo = TableStyleInfo(
                    name="TableStyleMedium2",
                    showFirstColumn=False,
                    showLastColumn=False,
                    showRowStripes=True,
                    showColumnStripes=False,
                )
                ws.add_table(tab)
            for idx, col in enumerate(df.columns, start=1):
                muestra = df[col].head(100).map(lambda v: len(str(v)) if pd.notna(v) else 0)
                ancho = max(len(str(col)), int(muestra.max()) if len(muestra) else 0)
                ws.column_dimensions[get_column_letter(idx)].width = min(max(ancho + 3, 10), 42)
    os.replace(tmp, DST_XLSX)

    print(f"OK -> {DST_XLSX} ({DST_XLSX.stat().st_size:,} bytes)")
    print(f"Hojas compactadas: {len(todas)} -> {len(final)}\n")
    for h, d in final.items():
        print(f"- {h[:31]} [tbl_{h[:31]}] | {len(d)} filas x {d.shape[1]} cols")


if __name__ == "__main__":
    main()
