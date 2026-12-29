#!/usr/bin/env python3
"""
Genera docs/resultados.html (autocontenido, funciona por file://, http.server y GitHub Pages)
y docs/archivo/resultados_auditoria.json cruzando:
  - data/historico_baloto.csv (formato ancho real: Baloto_1..5/SB y Revancha_1..5/SB)
  - docs/archivo/catalogo_predicciones.csv (Jugada Maestra LIVE y BACKTEST)
  - docs/archivo/**/jugadas_S*.csv (estrategias A/B/C ML_AUTO y APUESTA_USUARIO)
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
CSV_HIST = ROOT / "data" / "historico_baloto.csv"
DOCS_DIR = ROOT / "docs"
CATALOGO_CSV = DOCS_DIR / "archivo" / "catalogo_predicciones.csv"
OUT_JSON = DOCS_DIR / "archivo" / "resultados_auditoria.json"
OUT_HTML = DOCS_DIR / "resultados.html"

MU_AZAR = (5 * 5) / 43.0
VAR_AZAR = 5 * (5 / 43.0) * (38 / 43.0) * (38 / 42.0)
SIGMA_AZAR = math.sqrt(VAR_AZAR)
P_SB_AZAR = 1 / 16.0


def _es_sb(col: str) -> bool:
    cl = col.lower()
    return (
        "super" in cl
        or "extra" in cl
        or bool(re.search(r"(^|[_\-\s])sb\d*($|[_\-\s])", cl))
    )


def _num_orden(col: str) -> int:
    nums = re.findall(r"\d+", col)
    return int(nums[-1]) if nums else 999


def _es_entero_en_rango(serie: pd.Series, lo: int, hi: int) -> bool:
    vals = pd.to_numeric(serie, errors="coerce").dropna()
    return len(vals) > 0 and bool(vals.between(lo, hi).all()) and bool((vals % 1 == 0).all())


def _detectar_columnas_juego(df: pd.DataFrame, juego: str) -> tuple[list[str], str | None]:
    esperadas = [f"{juego}_{i}" for i in range(1, 6)]
    sb_esperada = f"{juego}_SB"
    if all(c in df.columns for c in esperadas):
        return esperadas, (sb_esperada if sb_esperada in df.columns else None)

    if juego.lower() == "baloto":
        cols_j = [c for c in df.columns if "baloto" in c.lower() and "rev" not in c.lower()]
    else:
        cols_j = [
            c for c in df.columns
            if "revancha" in c.lower() or re.search(r"(^|[_\-\s])rev\d*([_\-\s]|$)", c.lower())
        ]

    sb_cands = [c for c in cols_j if _es_sb(c) and _es_entero_en_rango(df[c], 1, 16)]
    col_sb = sb_cands[0] if sb_cands else None
    bal_cands = sorted(
        [
            c for c in cols_j
            if c != col_sb
            and not _es_sb(c)
            and not any(k in c.lower() for k in ("acum", "premio", "ganad", "fecha", "sorteo", "dia"))
            and _es_entero_en_rango(df[c], 1, 43)
        ],
        key=_num_orden,
    )
    return (bal_cands[:5] if len(bal_cands) == 5 else []), col_sb


def _parse_nums(val) -> list[int]:
    if pd.isna(val):
        return []
    return [int(x) for x in re.findall(r"\d+", str(val))]


def _clasificar_categoria(aciertos: int, sb_ok: bool) -> tuple[str, bool]:
    if aciertos == 5 and sb_ok:
        return "5 + SB (Premio Mayor)", True
    if aciertos == 5:
        return "5 Balotas (2do Premio)", True
    if aciertos == 4 and sb_ok:
        return "4 + SB (3er Premio)", True
    if aciertos == 4:
        return "4 Balotas (4to Premio)", True
    if aciertos == 3 and sb_ok:
        return "3 + SB (5to Premio)", True
    if aciertos == 3:
        return "3 Balotas (6to Premio)", True
    if aciertos == 2 and sb_ok:
        return "2 + SB (7mo Premio)", True
    if aciertos == 1 and sb_ok:
        return "1 + SB (Reintegro)", True
    if aciertos == 0 and sb_ok:
        return "0 + SB (Reintegro)", True
    return "Sin premio", False


def _cargar_oficiales() -> tuple[dict[int, dict], dict]:
    df = pd.read_csv(CSV_HIST)
    col_s = next((c for c in df.columns if "sorteo" in c.lower()), None)
    col_f = next((c for c in df.columns if "fecha" in c.lower()), None)
    col_d = next((c for c in df.columns if "dia" in c.lower()), None)
    if not col_s:
        raise RuntimeError(f"No se encontró columna de sorteo en {list(df.columns)}")

    cols_map = {}
    for juego in ("Baloto", "Revancha"):
        cb, csb = _detectar_columnas_juego(df, juego)
        if cb:
            cols_map[juego] = (cb, csb)
    if not cols_map:
        raise RuntimeError(f"No se detectaron columnas Baloto/Revancha en {list(df.columns)}")

    df["_s"] = pd.to_numeric(df[col_s], errors="coerce")
    oficiales: dict[int, dict] = {}
    for _, row in df.dropna(subset=["_s"]).iterrows():
        s = int(row["_s"])
        info = {
            "fecha": str(row[col_f])[:10] if col_f and pd.notna(row[col_f]) else "",
            "dia": str(row[col_d]).strip() if col_d and pd.notna(row[col_d]) else "",
            "juegos": {},
        }
        for juego, (cb, csb) in cols_map.items():
            vals = [row[c] for c in cb]
            if all(pd.notna(v) for v in vals):
                nums = sorted(int(round(float(v))) for v in vals)
                sb = int(round(float(row[csb]))) if csb and pd.notna(row[csb]) else None
                info["juegos"][juego] = {"nums": nums, "sb": sb}
        if info["juegos"]:
            oficiales[s] = info

    max_s = max(oficiales) if oficiales else 0
    meta = {
        "total_sorteos_csv": len(oficiales),
        "ultimo_sorteo_csv": max_s,
        "ultima_fecha_csv": oficiales[max_s]["fecha"] if max_s else "",
        "columnas_detectadas": {
            j: {"balotas": cb, "sb": csb} for j, (cb, csb) in cols_map.items()
        },
    }
    return oficiales, meta


def _construir_payload() -> dict:
    oficiales, meta_csv = _cargar_oficiales()
    if not CATALOGO_CSV.exists():
        raise FileNotFoundError(f"No existe {CATALOGO_CSV}. Ejecuta primero archivar_historico.py.")

    cat = pd.read_csv(CATALOGO_CSV).sort_values(
        ["sorteo_objetivo", "modo"], ascending=[False, True]
    )

    maestra: list[dict] = []
    estrategias: list[dict] = []

    for _, r in cat.iterrows():
        s = int(r["sorteo_objetivo"])
        modo = str(r["modo"]).strip()
        fecha = str(r["fecha_sorteo"])[:10] if pd.notna(r.get("fecha_sorteo")) else ""
        sem = str(r["semana_iso"]) if pd.notna(r.get("semana_iso")) else ""
        pdf_ok = bool(int(r["pdf_disponible"])) if pd.notna(r.get("pdf_disponible")) else False
        ruta_pdf = str(r["ruta_pdf"]) if pdf_ok and pd.notna(r.get("ruta_pdf")) else None
        of = oficiales.get(s)

        pred_nums = sorted(_parse_nums(r.get("jugada_maestra")))
        pred_sb = int(round(float(r["superbalota"]))) if pd.notna(r.get("superbalota")) else None

        if len(pred_nums) == 5:
            if of:
                for juego, data_of in of["juegos"].items():
                    ac = sorted(set(pred_nums) & set(data_of["nums"]))
                    sb_ok = (
                        pred_sb is not None
                        and data_of["sb"] is not None
                        and pred_sb == data_of["sb"]
                    )
                    cat_txt, es_premio = _clasificar_categoria(len(ac), sb_ok)
                    maestra.append({
                        "sorteo": s,
                        "fecha": of["fecha"] or fecha,
                        "dia": of["dia"],
                        "semana_iso": sem,
                        "modo": modo,
                        "juego": juego,
                        "origen": "CATALOGO",
                        "estrategia": "Jugada Maestra",
                        "estado": "EVALUADO",
                        "oficial_nums": data_of["nums"],
                        "oficial_sb": data_of["sb"],
                        "pred_nums": pred_nums,
                        "pred_sb": pred_sb,
                        "aciertos_nums": ac,
                        "aciertos": len(ac),
                        "sb_ok": sb_ok,
                        "categoria": cat_txt,
                        "es_premio": es_premio,
                        "ruta_pdf": ruta_pdf,
                    })
            else:
                maestra.append({
                    "sorteo": s,
                    "fecha": fecha,
                    "dia": "",
                    "semana_iso": sem,
                    "modo": modo,
                    "juego": "Ambos",
                    "origen": "CATALOGO",
                    "estrategia": "Jugada Maestra",
                    "estado": "PENDIENTE",
                    "oficial_nums": [],
                    "oficial_sb": None,
                    "pred_nums": pred_nums,
                    "pred_sb": pred_sb,
                    "aciertos_nums": [],
                    "aciertos": None,
                    "sb_ok": None,
                    "categoria": "Pendiente sorteo",
                    "es_premio": False,
                    "ruta_pdf": ruta_pdf,
                })

        ruta_jug_raw = r.get("ruta_csv_jugadas")
        ruta_jug = (DOCS_DIR / str(ruta_jug_raw)) if pd.notna(ruta_jug_raw) else None
        if ruta_jug and ruta_jug.is_file():
            df_j = pd.read_csv(ruta_jug)
            for _, jr in df_j.iterrows():
                estr = str(jr.get("estrategia", "ML_AUTO")).strip()
                if estr.upper() == "JUGADA_MAESTRA":
                    continue
                origen = str(jr.get("origen", "ML_AUTO")).strip()
                juego_raw = str(jr.get("juego", "")).strip()
                j_nums = sorted(_parse_nums(jr.get("numeros")))
                if len(j_nums) != 5:
                    continue
                j_sb = (
                    int(round(float(jr["superbalota"])))
                    if "superbalota" in jr and pd.notna(jr["superbalota"])
                    else None
                )

                if of:
                    clave = next(
                        (k for k in of["juegos"] if k.lower() == juego_raw.lower()), None
                    )
                    if not clave:
                        continue
                    data_of = of["juegos"][clave]
                    ac = sorted(set(j_nums) & set(data_of["nums"]))
                    sb_ok = (
                        j_sb is not None
                        and data_of["sb"] is not None
                        and j_sb == data_of["sb"]
                    )
                    cat_txt, es_premio = _clasificar_categoria(len(ac), sb_ok)
                    estrategias.append({
                        "sorteo": s,
                        "fecha": of["fecha"] or fecha,
                        "dia": of["dia"],
                        "semana_iso": sem,
                        "modo": modo,
                        "juego": clave,
                        "origen": origen,
                        "estrategia": estr,
                        "estado": "EVALUADO",
                        "oficial_nums": data_of["nums"],
                        "oficial_sb": data_of["sb"],
                        "pred_nums": j_nums,
                        "pred_sb": j_sb,
                        "aciertos_nums": ac,
                        "aciertos": len(ac),
                        "sb_ok": sb_ok,
                        "categoria": cat_txt,
                        "es_premio": es_premio,
                        "ruta_pdf": ruta_pdf,
                    })
                else:
                    estrategias.append({
                        "sorteo": s,
                        "fecha": fecha,
                        "dia": "",
                        "semana_iso": sem,
                        "modo": modo,
                        "juego": juego_raw or "N/D",
                        "origen": origen,
                        "estrategia": estr,
                        "estado": "PENDIENTE",
                        "oficial_nums": [],
                        "oficial_sb": None,
                        "pred_nums": j_nums,
                        "pred_sb": j_sb,
                        "aciertos_nums": [],
                        "aciertos": None,
                        "sb_ok": None,
                        "categoria": "Pendiente sorteo",
                        "es_premio": False,
                        "ruta_pdf": ruta_pdf,
                    })

    def _stats(rows: list[dict]) -> dict:
        ev = [x for x in rows if x["estado"] == "EVALUADO"]
        n = len(ev)
        if not n:
            return {"n": 0, "prom": 0.0, "mejor": 0, "sb_ok": 0, "premios": 0, "z": 0.0}
        tot_ac = sum(x["aciertos"] for x in ev)
        prom = tot_ac / n
        se = SIGMA_AZAR / math.sqrt(n)
        return {
            "n": n,
            "sorteos_unicos": len({x["sorteo"] for x in ev}),
            "aciertos_totales": tot_ac,
            "prom": round(prom, 4),
            "mejor": max(x["aciertos"] for x in ev),
            "sb_ok": sum(1 for x in ev if x["sb_ok"]),
            "premios": sum(1 for x in ev if x["es_premio"]),
            "z": round((prom - MU_AZAR) / se, 2),
            "p_cero_sb_pct": round(100.0 * ((1 - P_SB_AZAR) ** n), 1),
        }

    return {
        "generado_en": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "meta_csv": meta_csv,
        "teorico": {
            "mu_balotas": round(MU_AZAR, 4),
            "sigma_balota": round(SIGMA_AZAR, 4),
            "p_sb": P_SB_AZAR,
        },
        "resumen_global": {
            "maestra": _stats(maestra),
            "estrategias": _stats(estrategias),
        },
        "maestra": maestra,
        "estrategias": estrategias,
    }


HTML_TPL = r"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ML.Millonario — Resultados y Aciertos Reales</title>
  <style>
    :root {
      --navy: #0f172a; --navy-soft: #1e293b; --teal: #0f766e; --teal-bg: #ccfbf1;
      --teal-ring: #14b8a6; --amber: #b45309; --amber-bg: #fef3c7; --amber-ring: #f59e0b;
      --blue: #1d4ed8; --blue-bg: #dbeafe; --slate-bg: #e2e8f0;
      --bg: #f1f5f9; --card: #ffffff; --border: #cbd5e1; --muted: #475569;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--navy); line-height: 1.4; }
    header { background: var(--navy); color: #fff; padding: 22px 20px; border-bottom: 4px solid var(--teal-ring); }
    .wrap { max-width: 1240px; margin: 0 auto; padding: 0 16px; }
    header h1 { margin: 0 0 6px; font-size: 1.5rem; }
    header p { margin: 0; color: #cbd5e1; font-size: 0.92rem; }
    .nav-links { margin-top: 12px; display: flex; flex-wrap: wrap; gap: 10px; }
    .nav-links a { color: #fef3c7; text-decoration: none; font-size: 0.84rem; padding: 5px 10px; border: 1px solid #334155; border-radius: 6px; background: var(--navy-soft); }
    .nav-links a:hover { border-color: var(--teal-ring); }
    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 12px; margin: 18px 0; }
    .kpi { background: var(--card); border: 1px solid var(--border); border-top: 3px solid var(--navy); border-radius: 8px; padding: 12px 14px; }
    .kpi.teal { border-top-color: var(--teal); }
    .kpi.amber { border-top-color: var(--amber-ring); }
    .kpi .lbl { font-size: 0.71rem; text-transform: uppercase; color: var(--muted); font-weight: 700; letter-spacing: 0.03em; }
    .kpi .val { font-size: 1.38rem; font-weight: 800; margin-top: 3px; }
    .kpi .sub { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
    .panel { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 15px; margin-bottom: 16px; }
    .panel h2 { margin: 0 0 10px; font-size: 1.05rem; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; }
    .panel h2 small { font-weight: 500; font-size: 0.8rem; color: var(--muted); }
    .filters { display: flex; flex-wrap: wrap; gap: 9px; align-items: center; }
    input, select { padding: 7px 10px; border: 1px solid var(--border); border-radius: 6px; font-size: 0.88rem; background: #fff; color: var(--navy); }
    input[type="search"] { min-width: 220px; flex: 1; }
    .reset-btn { padding: 7px 12px; border: 1px solid var(--border); border-radius: 6px; background: #f8fafc; color: var(--navy); font-size: 0.84rem; font-weight: 600; cursor: pointer; }
    .reset-btn:hover { background: var(--slate-bg); }
    .bars { display: grid; gap: 9px; margin-top: 6px; }
    .bar-row { display: grid; grid-template-columns: 230px 1fr 215px; gap: 10px; align-items: center; font-size: 0.84rem; }
    .bar-track { position: relative; height: 22px; background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 999px; overflow: hidden; }
    .bar-fill { height: 100%; background: var(--navy-soft); border-radius: 999px; transition: width 0.25s ease; }
    .bar-fill.above { background: var(--teal); }
    .bar-fill.below { background: #64748b; }
    .bar-ref { position: absolute; top: 0; bottom: 0; width: 2px; background: #dc2626; z-index: 2; }
    .bar-meta { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.8rem; color: var(--muted); text-align: right; white-space: nowrap; }
    .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
    .tab-btn { border: 1px solid var(--border); background: #fff; color: var(--navy); padding: 8px 14px; border-radius: 8px; font-weight: 700; font-size: 0.88rem; cursor: pointer; }
    .tab-btn.active { background: var(--navy); color: #fff; border-color: var(--navy); }
    .scroll-x { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    th { background: var(--navy); color: #fff; text-align: left; padding: 8px 9px; font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.03em; white-space: nowrap; }
    td { padding: 8px 9px; border-bottom: 1px solid #e2e8f0; vertical-align: middle; }
    tr:nth-child(even) td { background: #f8fafc; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    .balls { display: inline-flex; align-items: center; gap: 4px; flex-wrap: nowrap; }
    .ball { display: inline-flex; align-items: center; justify-content: center; width: 26px; height: 26px; border-radius: 50%; font-size: 0.76rem; font-weight: 700; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #e2e8f0; color: var(--navy); border: 1px solid #cbd5e1; }
    .ball.official { background: #f8fafc; color: #334155; }
    .ball.hit { background: var(--teal); color: #fff; border-color: #0d9488; box-shadow: 0 0 0 2px rgba(20, 184, 166, 0.25); }
    .ball.sb { background: #fff; color: var(--amber); border: 1.5px solid var(--amber-ring); border-radius: 6px; margin-left: 4px; width: 28px; }
    .ball.sb.hit { background: var(--amber-ring); color: #fff; border-color: var(--amber); }
    .sep { color: #94a3b8; font-weight: 700; margin-left: 2px; font-size: 0.72rem; }
    .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; white-space: nowrap; }
    .b-live { background: var(--teal-bg); color: var(--teal); }
    .b-bt { background: var(--blue-bg); color: var(--blue); }
    .b-pend { background: var(--amber-bg); color: var(--amber); }
    .b-prize { background: #dcfce7; color: #166534; }
    .b-zero { background: #f1f5f9; color: #475569; }
    .b-hit { background: #ccfbf1; color: #0f766e; }
    .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.79rem; color: var(--muted); margin-top: 8px; }
    .legend-item { display: inline-flex; align-items: center; gap: 5px; }
    .nota { font-size: 0.8rem; color: var(--muted); margin: 8px 0 0; }
    .hidden { display: none; }
    @media (max-width: 720px) { .bar-row { grid-template-columns: 1fr; gap: 4px; } .bar-meta { text-align: left; } }
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <h1>ML.Millonario — Resultados y Aciertos Reales (fuera del PDF)</h1>
      <p id="hdr-sub">Cargando auditoría desde historico_baloto.csv y archivo semanal...</p>
      <div class="nav-links">
        <a href="index.html">← Dashboard principal</a>
        <a href="biblioteca.html">Biblioteca histórica</a>
        <a href="informe_ejecutivo_ml.xlsx" target="_blank" download>Informe vigente (Excel 100%/100%)</a>
        <a href="archivo/resultados_auditoria.json" download>Descargar JSON auditado</a>
      </div>
    </div>
  </header>

  <main class="wrap">
    <section class="kpis" id="kpi-grid"></section>

    <section class="panel">
      <div class="filters">
        <input id="f-q" type="search" placeholder="Buscar sorteo (#2750), fecha (2026-12), estrategia o balota (35)..." />
        <select id="f-modo">
          <option value="">Todos los modos</option>
          <option value="LIVE">Solo LIVE</option>
          <option value="BACKTEST">Solo BACKTEST</option>
        </select>
        <select id="f-juego">
          <option value="">Baloto + Revancha</option>
          <option value="Baloto">Solo Baloto</option>
          <option value="Revancha">Solo Revancha</option>
        </select>
        <select id="f-sem"><option value="">Todas las semanas</option></select>
        <select id="f-estr"><option value="">Todas las estrategias</option></select>
        <button class="reset-btn" id="btn-reset" type="button">Limpiar filtros</button>
      </div>
      <div class="legend">
        <span class="legend-item"><span class="ball hit" style="width:18px;height:18px;font-size:0.65rem;">12</span> Balota acertada</span>
        <span class="legend-item"><span class="ball sb hit" style="width:20px;height:18px;font-size:0.65rem;margin:0;">10</span> Superbalota acertada</span>
        <span class="legend-item"><span style="display:inline-block;width:10px;height:2px;background:#dc2626;"></span> Azar teórico (0.581 balotas/jugada)</span>
      </div>
    </section>

    <section class="panel">
      <h2>Promedio de aciertos por grupo vs. azar teórico <small>(escala 0.00 a 1.50 balotas/jugada)</small></h2>
      <div class="bars" id="bars-box"></div>
      <p class="nota" id="stat-note"></p>
    </section>

    <div class="tabs">
      <button class="tab-btn active" id="tab-all" type="button">Vista combinada</button>
      <button class="tab-btn" id="tab-maestra" type="button">Solo Jugada Maestra</button>
      <button class="tab-btn" id="tab-estr" type="button">Solo Estrategias ML_AUTO (A/B/C)</button>
    </div>

    <section class="panel scroll-x" id="sec-maestra">
      <h2>Jugada Maestra del catálogo vs. resultado oficial <small id="cnt-maestra"></small></h2>
      <table>
        <thead>
          <tr>
            <th>Sorteo / Fecha</th><th>Semana</th><th>Modo</th><th>Juego</th>
            <th>Resultado Oficial</th><th>Predicción (Jugada Maestra)</th>
            <th>Aciertos</th><th>SB</th><th>Categoría</th><th>PDF</th>
          </tr>
        </thead>
        <tbody id="tb-maestra"></tbody>
      </table>
    </section>

    <section class="panel scroll-x" id="sec-estr">
      <h2>Estrategias ML_AUTO (A / B / C) y apuestas registradas <small id="cnt-estr"></small></h2>
      <table>
        <thead>
          <tr>
            <th>Sorteo / Fecha</th><th>Origen</th><th>Juego</th><th>Estrategia</th>
            <th>Resultado Oficial</th><th>Predicción</th>
            <th>Aciertos</th><th>SB</th><th>Categoría</th>
          </tr>
        </thead>
        <tbody id="tb-estr"></tbody>
      </table>
    </section>
  </main>

  <script id="data-payload" type="application/json">__PAYLOAD_JSON__</script>
  <script>
    const PAYLOAD = JSON.parse(document.getElementById("data-payload").textContent);
    const MU = PAYLOAD.teorico.mu_balotas;
    const SIGMA = PAYLOAD.teorico.sigma_balota;
    const P_SB = PAYLOAD.teorico.p_sb;
    let TAB = "all";

    function esc(v) {
      return String(v ?? "").replace(/[&<>"']/g, ch => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[ch]));
    }
    function pad2(n) { return String(n).padStart(2, "0"); }

    function renderBalls(nums, sb, hitSet, sbHit, officialStyle) {
      if (!nums || !nums.length) return '<span class="mono" style="color:#64748b;">—</span>';
      const clsBase = officialStyle ? "ball official" : "ball";
      const items = nums.map(n => `<span class="${(!officialStyle && hitSet && hitSet.has(n)) ? "ball hit" : clsBase}">${pad2(n)}</span>`).join("");
      const sbHtml = (sb !== null && sb !== undefined)
        ? `<span class="sep">SB</span><span class="${(!officialStyle && sbHit) ? "ball sb hit" : "ball sb"}">${pad2(sb)}</span>`
        : "";
      return `<div class="balls">${items}${sbHtml}</div>`;
    }

    function calcStats(rows) {
      const ev = rows.filter(r => r.estado === "EVALUADO");
      const n = ev.length;
      if (!n) return { n: 0, pend: rows.length, prom: 0, mejor: 0, sbOk: 0, premios: 0, z: 0, pCeroSb: 100 };
      const tot = ev.reduce((a, b) => a + b.aciertos, 0);
      const prom = tot / n;
      const z = (prom - MU) / (SIGMA / Math.sqrt(n));
      return { n, pend: rows.length - n, tot, prom, mejor: Math.max(...ev.map(r => r.aciertos)), sbOk: ev.filter(r => r.sb_ok).length, premios: ev.filter(r => r.es_premio).length, z, pCeroSb: 100 * Math.pow(1 - P_SB, n) };
    }

    function matchRow(r) {
      const q = document.getElementById("f-q").value.trim().toLowerCase();
      const modo = document.getElementById("f-modo").value;
      const juego = document.getElementById("f-juego").value;
      const sem = document.getElementById("f-sem").value;
      const estr = document.getElementById("f-estr").value;
      if (modo && r.modo !== modo) return false;
      if (juego && r.juego !== juego && r.juego !== "Ambos") return false;
      if (sem && r.semana_iso !== sem) return false;
      if (estr && r.estrategia !== estr) return false;
      if (q) {
        const hay = [r.sorteo, r.fecha, r.semana_iso, r.modo, r.juego, r.origen, r.estrategia, (r.pred_nums || []).map(pad2).join("-"), (r.oficial_nums || []).map(pad2).join("-"), r.pred_sb !== null ? `sb${pad2(r.pred_sb)}` : "", r.categoria].join(" ").toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    }

    function renderKpis(mRows, eRows) {
      const sm = calcStats(mRows);
      const se = calcStats(eRows);
      const pendSorteos = new Set([...mRows, ...eRows].filter(r => r.estado === "PENDIENTE").map(r => r.sorteo)).size;
      const allEval = [...mRows, ...eRows].filter(r => r.estado === "EVALUADO");
      const totalPremios = allEval.filter(r => r.es_premio).length;
      document.getElementById("kpi-grid").innerHTML = `
        <div class="kpi"><div class="lbl">Jugada Maestra (Evaluadas)</div><div class="val">${sm.n ? `${sm.prom.toFixed(2)} / 5` : "—"}</div><div class="sub">${sm.n} eval. · ${sm.tot || 0} aciertos · mejor ${sm.mejor}/5 · z=${sm.z >= 0 ? "+" : ""}${sm.z.toFixed(2)}</div></div>
        <div class="kpi teal"><div class="lbl">ML_AUTO A/B/C (Evaluadas)</div><div class="val">${se.n ? `${se.prom.toFixed(2)} / 5` : "—"}</div><div class="sub">${se.n} eval. · ${se.tot || 0} aciertos · mejor ${se.mejor}/5 · z=${se.z >= 0 ? "+" : ""}${se.z.toFixed(2)}</div></div>
        <div class="kpi amber"><div class="lbl">Superbalota (Maestra | A/B/C)</div><div class="val">${sm.sbOk}/${sm.n} &nbsp;|&nbsp; ${se.sbOk}/${se.n}</div><div class="sub">Azar teórico: ${(P_SB * 100).toFixed(2)}% por jugada</div></div>
        <div class="kpi"><div class="lbl">Premios / Categoría pagada</div><div class="val">${totalPremios}</div><div class="sub">0+SB o superior (entre ${allEval.length} eval. visibles)</div></div>
        <div class="kpi"><div class="lbl">Sorteos pendientes</div><div class="val">${pendSorteos}</div><div class="sub">CSV cerrado en #${PAYLOAD.meta_csv.ultimo_sorteo_csv} (${esc(PAYLOAD.meta_csv.ultima_fecha_csv)})</div></div>`;
    }

    function renderBars(mRows, eRows) {
      const grupos = [
        { lbl: "Maestra — BACKTEST (Baloto)", rows: mRows.filter(r => r.modo === "BACKTEST" && r.juego === "Baloto") },
        { lbl: "Maestra — BACKTEST (Revancha)", rows: mRows.filter(r => r.modo === "BACKTEST" && r.juego === "Revancha") },
        { lbl: "Maestra — LIVE (Baloto)", rows: mRows.filter(r => r.modo === "LIVE" && r.juego === "Baloto") },
        { lbl: "Maestra — LIVE (Revancha)", rows: mRows.filter(r => r.modo === "LIVE" && r.juego === "Revancha") },
      ];
      [...new Set(eRows.map(r => r.estrategia))].sort().forEach(en => grupos.push({ lbl: en, rows: eRows.filter(r => r.estrategia === en) }));
      grupos.push({ lbl: "ML_AUTO — Solo Baloto", rows: eRows.filter(r => r.juego === "Baloto") });
      grupos.push({ lbl: "ML_AUTO — Solo Revancha", rows: eRows.filter(r => r.juego === "Revancha") });

      const maxScale = 1.5;
      const refPct = (MU / maxScale) * 100;
      const html = grupos.map(g => {
        const s = calcStats(g.rows);
        if (!s.n) return "";
        const wPct = Math.min(100, (s.prom / maxScale) * 100);
        return `<div class="bar-row"><div><strong>${esc(g.lbl)}</strong></div><div class="bar-track"><div class="${s.prom >= MU ? "bar-fill above" : "bar-fill below"}" style="width:${wPct.toFixed(1)}%"></div><div class="bar-ref" style="left:${refPct.toFixed(1)}%" title="Azar teórico ${MU.toFixed(3)}"></div></div><div class="bar-meta">${s.prom.toFixed(2)}/5 · N=${s.n} · max ${s.mejor}</div></div>`;
      }).filter(Boolean).join("");
      document.getElementById("bars-box").innerHTML = html || '<p class="nota">Sin datos evaluados para el filtro actual.</p>';
      const sm = calcStats(mRows);
      const se = calcStats(eRows);
      document.getElementById("stat-note").textContent =
        `Referencia estadística: azar esperado = ${MU.toFixed(3)} balotas/jugada (σ=${SIGMA.toFixed(3)}). Un |z| < 1.96 cae dentro del ruido normal al 95%. Probabilidad de 0 SB acertadas por puro azar: ${sm.n ? `${sm.pCeroSb.toFixed(1)}% en ${sm.n} eval. Maestra` : "N/A"}${se.n ? ` y ${se.pCeroSb.toFixed(1)}% en ${se.n} eval. A/B/C` : ""}.`;
    }

    function renderTables(mRows, eRows) {
      document.getElementById("cnt-maestra").textContent = `(${mRows.length} filas)`;
      document.getElementById("cnt-estr").textContent = `(${eRows.length} filas)`;
      document.getElementById("tb-maestra").innerHTML = mRows.length ? mRows.map(r => {
        const pend = r.estado === "PENDIENTE";
        const pdfLink = r.ruta_pdf ? `<a href="${esc(r.ruta_pdf)}" target="_blank" style="color:#b45309;font-weight:700;text-decoration:none;">PDF</a>` : "—";
        return `<tr>
          <td class="mono"><strong>#${r.sorteo}</strong><br><span style="font-size:0.74rem;color:#64748b;">${esc(r.fecha)}</span></td>
          <td class="mono">${esc(r.semana_iso)}</td>
          <td><span class="badge ${r.modo === "LIVE" ? "b-live" : "b-bt"}">${esc(r.modo)}</span></td>
          <td><strong>${esc(r.juego)}</strong></td>
          <td>${pend ? '<span class="badge b-pend">Pendiente CSV</span>' : renderBalls(r.oficial_nums, r.oficial_sb, null, false, true)}</td>
          <td>${renderBalls(r.pred_nums, r.pred_sb, new Set(r.aciertos_nums || []), Boolean(r.sb_ok), false)}</td>
          <td><span class="badge ${pend ? "b-pend" : (r.aciertos > 0 ? "b-hit" : "b-zero")}">${pend ? "—" : `${r.aciertos}/5`}</span></td>
          <td class="mono">${pend ? "—" : (r.sb_ok ? "<strong style='color:#b45309;'>SI</strong>" : "NO")}</td>
          <td><span class="badge ${pend ? "b-pend" : (r.es_premio ? "b-prize" : "b-zero")}">${esc(r.categoria)}</span></td>
          <td>${pdfLink}</td></tr>`;
      }).join("") : '<tr><td colspan="10" style="text-align:center;color:#64748b;padding:18px;">Sin filas para el filtro actual.</td></tr>';

      document.getElementById("tb-estr").innerHTML = eRows.length ? eRows.map(r => {
        const pend = r.estado === "PENDIENTE";
        return `<tr>
          <td class="mono"><strong>#${r.sorteo}</strong><br><span style="font-size:0.74rem;color:#64748b;">${esc(r.fecha)}</span></td>
          <td class="mono" style="font-size:0.76rem;">${esc(r.origen)}</td>
          <td><strong>${esc(r.juego)}</strong></td>
          <td>${esc(r.estrategia)}</td>
          <td>${pend ? '<span class="badge b-pend">Pendiente CSV</span>' : renderBalls(r.oficial_nums, r.oficial_sb, null, false, true)}</td>
          <td>${renderBalls(r.pred_nums, r.pred_sb, new Set(r.aciertos_nums || []), Boolean(r.sb_ok), false)}</td>
          <td><span class="badge ${pend ? "b-pend" : (r.aciertos > 0 ? "b-hit" : "b-zero")}">${pend ? "—" : `${r.aciertos}/5`}</span></td>
          <td class="mono">${pend ? "—" : (r.sb_ok ? "<strong style='color:#b45309;'>SI</strong>" : "NO")}</td>
          <td><span class="badge ${pend ? "b-pend" : (r.es_premio ? "b-prize" : "b-zero")}">${esc(r.categoria)}</span></td></tr>`;
      }).join("") : '<tr><td colspan="9" style="text-align:center;color:#64748b;padding:18px;">Sin filas para el filtro actual.</td></tr>';
    }

    function aplicarTab() {
      document.getElementById("sec-maestra").classList.toggle("hidden", TAB === "estr");
      document.getElementById("sec-estr").classList.toggle("hidden", TAB === "maestra");
      document.getElementById("tab-all").classList.toggle("active", TAB === "all");
      document.getElementById("tab-maestra").classList.toggle("active", TAB === "maestra");
      document.getElementById("tab-estr").classList.toggle("active", TAB === "estr");
    }

    function actualizar() {
      const mRows = PAYLOAD.maestra.filter(matchRow);
      const eRows = PAYLOAD.estrategias.filter(matchRow);
      renderKpis(mRows, eRows);
      renderBars(mRows, eRows);
      renderTables(mRows, eRows);
      aplicarTab();
    }

    (function init() {
      document.getElementById("hdr-sub").textContent = `Actualizado: ${PAYLOAD.generado_en} · Base oficial: ${PAYLOAD.meta_csv.total_sorteos_csv} sorteos cerrados en #${PAYLOAD.meta_csv.ultimo_sorteo_csv} (${PAYLOAD.meta_csv.ultima_fecha_csv}).`;
      const selSem = document.getElementById("f-sem");
      [...new Set([...PAYLOAD.maestra, ...PAYLOAD.estrategias].map(r => r.semana_iso).filter(Boolean))].sort().reverse().forEach(s => {
        const opt = document.createElement("option"); opt.value = s; opt.textContent = s; selSem.appendChild(opt);
      });
      const selEstr = document.getElementById("f-estr");
      [...new Set([...PAYLOAD.maestra, ...PAYLOAD.estrategias].map(r => r.estrategia).filter(Boolean))].sort().forEach(e => {
        const opt = document.createElement("option"); opt.value = e; opt.textContent = e; selEstr.appendChild(opt);
      });
      ["f-q", "f-modo", "f-juego", "f-sem", "f-estr"].forEach(id => {
        document.getElementById(id).addEventListener("input", actualizar);
        document.getElementById(id).addEventListener("change", actualizar);
      });
      document.getElementById("btn-reset").addEventListener("click", () => {
        document.getElementById("f-q").value = "";
        ["f-modo", "f-juego", "f-sem", "f-estr"].forEach(id => document.getElementById(id).value = "");
        actualizar();
      });
      document.getElementById("tab-all").addEventListener("click", () => { TAB = "all"; aplicarTab(); });
      document.getElementById("tab-maestra").addEventListener("click", () => { TAB = "maestra"; aplicarTab(); });
      document.getElementById("tab-estr").addEventListener("click", () => { TAB = "estr"; aplicarTab(); });
      actualizar();
    })();
  </script>
</body>
</html>
"""


def main() -> None:
    payload = _construir_payload()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    json_safe = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    OUT_HTML.write_text(HTML_TPL.replace("__PAYLOAD_JSON__", json_safe), encoding="utf-8")

    sm = payload["resumen_global"]["maestra"]
    se = payload["resumen_global"]["estrategias"]
    print(f"OK: generado {OUT_HTML} y {OUT_JSON}")
    print(f"  Maestra   -> eval={sm['n']} | prom={sm['prom']:.2f}/5 | mejor={sm['mejor']}/5 | SB={sm['sb_ok']}/{sm['n']}")
    print(f"  A/B/C     -> eval={se['n']} | prom={se['prom']:.2f}/5 | mejor={se['mejor']}/5 | SB={se['sb_ok']}/{se['n']}")


if __name__ == "__main__":
    main()
