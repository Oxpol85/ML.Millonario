#!/usr/bin/env python3
"""
Biblioteca histórica multi-semana para ML.Millonario.

Modos:
  --modo live
      1) Archiva la corrida vigente (#sorteo_objetivo) en docs/archivo/YYYY/YYYY-Www/Sxxxx_FECHA_Www_LIVE/
         (PDF + diagnostico JSON + jugadas CSV + metadata JSON).
      2) Indexa sorteos LIVE previos registrados en MySQL (seguimiento_sorteos, origen='ML_AUTO')
         exportando sus jugadas CSV (sin inventar PDFs si no existían).
      3) Actualiza MySQL (archivo_informes), catalogo_predicciones.csv/json y docs/biblioteca.html.

  --modo backtest --desde YYYY-MM-DD [--hasta YYYY-MM-DD]
      Recalcula reportes retrospectivos estrictamente sin fuga de datos (< t) recortando
      data/historico_baloto.csv y restaurando TODOS los archivos vivos al terminar.
      Exige que portfolio_ds.py tenga el candado MLM_NO_DB_WRITE para no tocar seguimiento_sorteos.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from portfolio_ds import obtener_engine_mysql

ROOT = Path(__file__).resolve().parent
CSV_HIST = ROOT / "data" / "historico_baloto.csv"
DOCS_DIR = ROOT / "docs"
REPORTS_DIR = ROOT / "reports"
ARCHIVO_DIR = DOCS_DIR / "archivo"
PAQUETES_DIR = ARCHIVO_DIR / "paquetes"
CATALOGO_CSV = ARCHIVO_DIR / "catalogo_predicciones.csv"
CATALOGO_JSON = ARCHIVO_DIR / "catalogo_predicciones.json"
BIBLIOTECA_HTML = DOCS_DIR / "biblioteca.html"

DIAS_WEEKDAY = {
    "lunes": 0,
    "martes": 1,
    "miercoles": 2,
    "jueves": 3,
    "viernes": 4,
    "sabado": 5,
    "domingo": 6,
}

ARCHIVOS_RESTAURABLES = [
    CSV_HIST,
    REPORTS_DIR / "diagnostico_ml.json",
    REPORTS_DIR / "bitacora_seguimiento.csv",
    DOCS_DIR / "diagnostico_mlp.json",
    DOCS_DIR / "comparativa_rf_mlp.json",
    DOCS_DIR / "auditoria_profunda.json",
    DOCS_DIR / "diagnostico_estandar.json",
    DOCS_DIR / "informe_ejecutivo_ml.xlsx",
    DOCS_DIR / "reporte_trabajo.txt",
    DOCS_DIR / "index.html",
]

BIBLIOTECA_HTML_TPL = r"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ML.Millonario — Biblioteca Histórica de Predicciones</title>
  <style>
    :root {
      --navy: #0f172a;
      --navy-soft: #1e293b;
      --teal: #0f766e;
      --teal-bg: #ccfbf1;
      --amber: #b45309;
      --amber-bg: #fef3c7;
      --blue-bg: #dbeafe;
      --blue: #1d4ed8;
      --bg: #f1f5f9;
      --card: #ffffff;
      --border: #cbd5e1;
      --muted: #475569;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--navy);
    }
    header {
      background: var(--navy);
      color: #fff;
      padding: 24px 20px;
      border-bottom: 4px solid var(--amber);
    }
    .wrap { max-width: 1180px; margin: 0 auto; padding: 0 16px; }
    header h1 { margin: 0 0 6px; font-size: 1.55rem; }
    header p { margin: 0; color: #cbd5e1; font-size: 0.94rem; }
    .nav-links { margin-top: 12px; display: flex; flex-wrap: wrap; gap: 10px; }
    .nav-links a {
      color: #fef3c7;
      text-decoration: none;
      font-size: 0.85rem;
      padding: 5px 10px;
      border: 1px solid #334155;
      border-radius: 6px;
      background: #1e293b;
    }
    .nav-links a:hover { border-color: #f59e0b; }
    .kpis {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      margin: 18px 0;
    }
    .kpi {
      background: var(--card);
      border: 1px solid var(--border);
      border-top: 3px solid var(--navy);
      border-radius: 8px;
      padding: 12px 14px;
    }
    .kpi .lbl { font-size: 0.72rem; text-transform: uppercase; color: var(--muted); font-weight: 700; }
    .kpi .val { font-size: 1.4rem; font-weight: 800; margin-top: 4px; }
    .panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px;
      margin-bottom: 16px;
    }
    .filters {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
    }
    input, select {
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 6px;
      font-size: 0.9rem;
      background: #fff;
      color: var(--navy);
    }
    input[type="search"] { min-width: 240px; flex: 1; }
    .zips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
    .zip-btn {
      display: inline-block;
      background: var(--navy-soft);
      color: #fff;
      text-decoration: none;
      padding: 6px 11px;
      border-radius: 6px;
      font-size: 0.82rem;
      font-weight: 600;
    }
    .zip-btn:hover { background: var(--teal); }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th {
      background: var(--navy);
      color: #fff;
      text-align: left;
      padding: 9px 10px;
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
    td { padding: 9px 10px; border-bottom: 1px solid #e2e8f0; vertical-align: middle; }
    tr:nth-child(even) td { background: #f8fafc; }
    .badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.73rem;
      font-weight: 700;
    }
    .badge-live { background: var(--teal-bg); color: var(--teal); }
    .badge-backtest { background: var(--blue-bg); color: var(--blue); }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    .dl a {
      display: inline-block;
      margin-right: 5px;
      margin-bottom: 3px;
      padding: 3px 8px;
      border-radius: 5px;
      font-size: 0.76rem;
      font-weight: 700;
      text-decoration: none;
      border: 1px solid var(--border);
      color: var(--navy);
      background: #fff;
    }
    .dl a.pdf { background: var(--amber-bg); border-color: #f59e0b; color: var(--amber); }
    .dl a:hover { border-color: var(--navy); }
    .nota { font-size: 0.8rem; color: var(--muted); margin-top: 8px; }
    .scroll-x { overflow-x: auto; }
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <h1>ML.Millonario — Biblioteca Histórica de Predicciones</h1>
      <p>Archivo reproducible por semana ISO, sorteo objetivo y modalidad (<strong>LIVE</strong> vs. <strong>BACKTEST</strong> sin fuga de datos).</p>
      <div class="nav-links">
        <a href="index.html">← Dashboard principal</a>
        <a href="resultados.html">Resultados y aciertos</a>
        <a href="informe_ejecutivo_ml.xlsx" target="_blank" download>Informe vigente (Excel 100%/100%)</a>
        <a href="archivo/catalogo_predicciones.csv" download>Catálogo maestro (CSV)</a>
        <a href="archivo/catalogo_predicciones.json" download>Catálogo maestro (JSON)</a>
      </div>
    </div>
  </header>

  <main class="wrap">
    <section class="kpis">
      <div class="kpi"><div class="lbl">Registros archivados</div><div class="val" id="k-total">—</div></div>
      <div class="kpi"><div class="lbl">Predicciones LIVE</div><div class="val" id="k-live">—</div></div>
      <div class="kpi"><div class="lbl">Backtests sin fuga</div><div class="val" id="k-bt">—</div></div>
      <div class="kpi"><div class="lbl">Semanas ISO cubiertas</div><div class="val" id="k-sem">—</div></div>
    </section>

    <section class="panel">
      <div class="filters">
        <input id="f-q" type="search" placeholder="Buscar por sorteo (#2752), fecha (2026-12) o balota (25)..." />
        <select id="f-sem"><option value="">Todas las semanas</option></select>
        <select id="f-modo">
          <option value="">Todos los modos</option>
          <option value="LIVE">Solo LIVE</option>
          <option value="BACKTEST">Solo BACKTEST</option>
        </select>
      </div>
      <div id="zips" class="zips"></div>
      <p class="nota" id="meta-info">Cargando catálogo...</p>
    </section>

    <section class="panel scroll-x">
      <table>
        <thead>
          <tr>
            <th>Sorteo</th>
            <th>Fecha</th>
            <th>Semana</th>
            <th>Modo</th>
            <th>Jugada Maestra</th>
            <th>Base</th>
            <th>Descargas</th>
          </tr>
        </thead>
        <tbody id="tbody"></tbody>
      </table>
    </section>
  </main>

  <script>
    let DATA = [];

    function renderTabla() {
      const q = document.getElementById("f-q").value.trim().toLowerCase();
      const sem = document.getElementById("f-sem").value;
      const modo = document.getElementById("f-modo").value;
      const tbody = document.getElementById("tbody");

      const filtrado = DATA.filter(r => {
        if (sem && r.semana_iso !== sem) return false;
        if (modo && r.modo !== modo) return false;
        if (q) {
          const hay = `${r.sorteo_objetivo} ${r.fecha_sorteo || ""} ${r.semana_iso} ${r.jugada_maestra || ""} ${r.superbalota ?? ""} ${r.modo}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });

      if (!filtrado.length) {
        tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:#64748b;padding:20px;">Sin resultados para el filtro actual.</td></tr>';
        return;
      }

      tbody.innerHTML = filtrado.map(r => {
        const badgeCls = r.modo === "LIVE" ? "badge-live" : "badge-backtest";
        const jugada = r.jugada_maestra
          ? `<span class="mono"><strong>${r.jugada_maestra}</strong> | SB ${String(r.superbalota ?? "—").padStart(2, "0")}</span>`
          : "—";
        const base = r.sorteo_base ? `#${r.sorteo_base}` : "—";
        const links = [];
        if (r.ruta_pdf && r.pdf_disponible) {
          links.push(`<a class="pdf" href="${r.ruta_pdf}" target="_blank">PDF</a>`);
        }
        if (r.ruta_json) {
          links.push(`<a href="${r.ruta_json}" download>JSON</a>`);
        }
        if (r.ruta_csv_jugadas) {
          links.push(`<a href="${r.ruta_csv_jugadas}" download>CSV</a>`);
        }
        return `<tr>
          <td class="mono"><strong>#${r.sorteo_objetivo}</strong></td>
          <td class="mono">${r.fecha_sorteo || "—"}</td>
          <td class="mono">${r.semana_iso}</td>
          <td><span class="badge ${badgeCls}">${r.modo}</span></td>
          <td>${jugada}</td>
          <td class="mono">${base}</td>
          <td class="dl">${links.join("") || "—"}</td>
        </tr>`;
      }).join("");
    }

    async function cargar() {
      try {
        const resp = await fetch("archivo/catalogo_predicciones.json", { cache: "no-store" });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const payload = await resp.json();
        DATA = payload.registros || [];

        const liveN = DATA.filter(r => r.modo === "LIVE").length;
        const btN = DATA.filter(r => r.modo === "BACKTEST").length;
        const semanas = [...new Set(DATA.map(r => r.semana_iso))].sort().reverse();

        document.getElementById("k-total").textContent = DATA.length;
        document.getElementById("k-live").textContent = liveN;
        document.getElementById("k-bt").textContent = btN;
        document.getElementById("k-sem").textContent = semanas.length;

        const selSem = document.getElementById("f-sem");
        semanas.forEach(s => {
          const opt = document.createElement("option");
          opt.value = s; opt.textContent = s;
          selSem.appendChild(opt);
        });

        const zipsDiv = document.getElementById("zips");
        (payload.paquetes || []).forEach(p => {
          const a = document.createElement("a");
          a.className = "zip-btn";
          a.href = p.ruta;
          a.setAttribute("download", "");
          a.textContent = `Descargar paquete ${p.mes} (${p.tamano_mb} MB)`;
          zipsDiv.appendChild(a);
        });

        document.getElementById("meta-info").textContent =
          `Actualizado: ${payload.generado_en || "N/D"} · LIVE = emitido antes del sorteo oficial · BACKTEST = recalculado con datos estrictamente < t.`;

        renderTabla();
      } catch (err) {
        document.getElementById("meta-info").textContent =
          "No se pudo cargar catalogo_predicciones.json (abre esta página vía GitHub Pages o servidor local http.server).";
      }
    }

    document.getElementById("f-q").addEventListener("input", renderTabla);
    document.getElementById("f-sem").addEventListener("change", renderTabla);
    document.getElementById("f-modo").addEventListener("change", renderTabla);
    cargar();
  </script>
</body>
</html>
"""


def _norm_txt(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", str(s).strip().lower())
        if not unicodedata.combining(c)
    )


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _semana_iso(fecha_iso: str) -> str:
    dt = datetime.strptime(fecha_iso, "%Y-%m-%d").date()
    iso = dt.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def _calcular_fecha_objetivo(fecha_base: str, dia_obj: str | None) -> str:
    dt_base = datetime.strptime(fecha_base, "%Y-%m-%d").date()
    if dia_obj:
        clave = _norm_txt(dia_obj)
        for nom, wd in DIAS_WEEKDAY.items():
            if nom in clave:
                delta = (wd - dt_base.weekday()) % 7
                if delta == 0:
                    delta = 7
                return (pd.Timestamp(dt_base) + pd.Timedelta(days=delta)).strftime("%Y-%m-%d")
    # Fallback Baloto Lun(0)/Mié(2)/Sáb(5)
    sig = min(((wd - dt_base.weekday()) % 7) or 7 for wd in (0, 2, 5))
    return (pd.Timestamp(dt_base) + pd.Timedelta(days=sig)).strftime("%Y-%m-%d")


def _carpeta_destino(sorteo: int, fecha_iso: str, modo: str) -> tuple[Path, str]:
    sem = _semana_iso(fecha_iso)
    anio = fecha_iso[:4]
    nombre = f"S{sorteo}_{fecha_iso}_W{sem.split('-W')[1]}_{modo}"
    return ARCHIVO_DIR / anio / sem / nombre, sem


def _asegurar_tabla_archivo(engine) -> None:
    if engine.dialect.name == "sqlite":
        ddl = """
        CREATE TABLE IF NOT EXISTS archivo_informes (
            sorteo_objetivo INTEGER NOT NULL,
            modo TEXT NOT NULL CHECK (modo IN ('LIVE', 'BACKTEST')),
            fecha_sorteo TEXT NULL,
            semana_iso TEXT NOT NULL,
            sorteo_base INTEGER NULL,
            jugada_maestra TEXT NULL,
            superbalota INTEGER NULL,
            suma INTEGER NULL,
            paridad TEXT NULL,
            altos_gt31 INTEGER NULL,
            ruta_carpeta TEXT NOT NULL,
            ruta_pdf TEXT NULL,
            ruta_json TEXT NULL,
            ruta_csv_jugadas TEXT NULL,
            pdf_disponible INTEGER NOT NULL DEFAULT 0,
            sha256_csv TEXT NULL,
            generado_en TEXT NOT NULL,
            PRIMARY KEY (sorteo_objetivo, modo)
        );
        """
    else:
        ddl = """
        CREATE TABLE IF NOT EXISTS archivo_informes (
            sorteo_objetivo INT NOT NULL,
            modo ENUM('LIVE', 'BACKTEST') NOT NULL,
            fecha_sorteo DATE NULL,
            semana_iso VARCHAR(10) NOT NULL,
            sorteo_base INT NULL,
            jugada_maestra VARCHAR(32) NULL,
            superbalota INT NULL,
            suma INT NULL,
            paridad VARCHAR(16) NULL,
            altos_gt31 INT NULL,
            ruta_carpeta VARCHAR(255) NOT NULL,
            ruta_pdf VARCHAR(255) NULL,
            ruta_json VARCHAR(255) NULL,
            ruta_csv_jugadas VARCHAR(255) NULL,
            pdf_disponible TINYINT(1) NOT NULL DEFAULT 0,
            sha256_csv VARCHAR(64) NULL,
            generado_en DATETIME NOT NULL,
            PRIMARY KEY (sorteo_objetivo, modo)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
        """
    with engine.begin() as conn:
        conn.execute(text(ddl))


def _upsert_registro(engine, reg: dict) -> None:
    if engine.dialect.name == "sqlite":
        sql = text("""
            INSERT INTO archivo_informes (
                sorteo_objetivo, modo, fecha_sorteo, semana_iso, sorteo_base,
                jugada_maestra, superbalota, suma, paridad, altos_gt31,
                ruta_carpeta, ruta_pdf, ruta_json, ruta_csv_jugadas,
                pdf_disponible, sha256_csv, generado_en
            ) VALUES (
                :sorteo_objetivo, :modo, :fecha_sorteo, :semana_iso, :sorteo_base,
                :jugada_maestra, :superbalota, :suma, :paridad, :altos_gt31,
                :ruta_carpeta, :ruta_pdf, :ruta_json, :ruta_csv_jugadas,
                :pdf_disponible, :sha256_csv, :generado_en
            )
            ON CONFLICT (sorteo_objetivo, modo) DO UPDATE SET
                fecha_sorteo = excluded.fecha_sorteo,
                semana_iso = excluded.semana_iso,
                sorteo_base = excluded.sorteo_base,
                jugada_maestra = excluded.jugada_maestra,
                superbalota = excluded.superbalota,
                suma = excluded.suma,
                paridad = excluded.paridad,
                altos_gt31 = excluded.altos_gt31,
                ruta_carpeta = excluded.ruta_carpeta,
                ruta_pdf = CASE
                    WHEN excluded.pdf_disponible = 1 OR COALESCE(archivo_informes.pdf_disponible, 0) = 0
                    THEN excluded.ruta_pdf
                    ELSE archivo_informes.ruta_pdf
                END,
                ruta_json = COALESCE(excluded.ruta_json, archivo_informes.ruta_json),
                ruta_csv_jugadas = COALESCE(excluded.ruta_csv_jugadas, archivo_informes.ruta_csv_jugadas),
                pdf_disponible = MAX(COALESCE(archivo_informes.pdf_disponible, 0), COALESCE(excluded.pdf_disponible, 0)),
                sha256_csv = COALESCE(excluded.sha256_csv, archivo_informes.sha256_csv),
                generado_en = excluded.generado_en;
        """)
    else:
        sql = text("""
            INSERT INTO archivo_informes (
                sorteo_objetivo, modo, fecha_sorteo, semana_iso, sorteo_base,
                jugada_maestra, superbalota, suma, paridad, altos_gt31,
                ruta_carpeta, ruta_pdf, ruta_json, ruta_csv_jugadas,
                pdf_disponible, sha256_csv, generado_en
            ) VALUES (
                :sorteo_objetivo, :modo, :fecha_sorteo, :semana_iso, :sorteo_base,
                :jugada_maestra, :superbalota, :suma, :paridad, :altos_gt31,
                :ruta_carpeta, :ruta_pdf, :ruta_json, :ruta_csv_jugadas,
                :pdf_disponible, :sha256_csv, :generado_en
            )
            ON DUPLICATE KEY UPDATE
                fecha_sorteo = VALUES(fecha_sorteo),
                semana_iso = VALUES(semana_iso),
                sorteo_base = VALUES(sorteo_base),
                jugada_maestra = VALUES(jugada_maestra),
                superbalota = VALUES(superbalota),
                suma = VALUES(suma),
                paridad = VALUES(paridad),
                altos_gt31 = VALUES(altos_gt31),
                ruta_carpeta = VALUES(ruta_carpeta),
                ruta_pdf = IF(VALUES(pdf_disponible) = 1 OR pdf_disponible = 0, VALUES(ruta_pdf), ruta_pdf),
                ruta_json = COALESCE(VALUES(ruta_json), ruta_json),
                ruta_csv_jugadas = COALESCE(VALUES(ruta_csv_jugadas), ruta_csv_jugadas),
                pdf_disponible = GREATEST(pdf_disponible, VALUES(pdf_disponible)),
                sha256_csv = COALESCE(VALUES(sha256_csv), sha256_csv),
                generado_en = VALUES(generado_en);
        """)
    with engine.begin() as conn:
        conn.execute(sql, reg)


def _extraer_metricas_estandar(est: dict, juego: str = "Baloto") -> dict:
    juegos_dict = est.get("juegos")
    src = juegos_dict.get(juego, est) if isinstance(juegos_dict, dict) else est
    nums = [
        int(e["numero_fijado"])
        for e in src.get("expedientes_6_posiciones", [])
        if "numero_fijado" in e
    ]
    sb = None
    if "expediente_superbalota" in src and "numero_fijado" in src["expediente_superbalota"]:
        sb = int(src["expediente_superbalota"]["numero_fijado"])
    elif "jugada_maestra" in src and "sb" in src["jugada_maestra"]:
        sb = int(src["jugada_maestra"]["sb"])

    if nums:
        jugada = "-".join(f"{n:02d}" for n in nums)
        suma = sum(nums)
        pares = sum(1 for n in nums if n % 2 == 0)
        paridad = f"{pares}P/{len(nums) - pares}I"
        altos = sum(1 for n in nums if n > 31)
    else:
        jugada, suma, paridad, altos = None, None, None, None

    return {
        "jugada_maestra": jugada,
        "superbalota": sb,
        "suma": suma,
        "paridad": paridad,
        "altos_gt31": altos,
    }


def _archivar_corrida_actual(engine, modo: str, fecha_override: str | None = None, sorteo_override: int | None = None) -> dict:
    diag_ml = json.loads((REPORTS_DIR / "diagnostico_ml.json").read_text(encoding="utf-8"))
    est = json.loads((DOCS_DIR / "diagnostico_estandar.json").read_text(encoding="utf-8"))

    _df_tmp = None
    def _cargar_csv():
        nonlocal _df_tmp
        if _df_tmp is None:
            _df_tmp = pd.read_csv(CSV_HIST)
        return _df_tmp

    _sb_raw = diag_ml.get("ultimo_sorteo_base") or diag_ml.get("ultimo_sorteo")
    if _sb_raw is None:
        _d = _cargar_csv()
        _cs = next(c for c in _d.columns if "sorteo" in c.lower())
        _sb_raw = int(pd.to_numeric(_d[_cs], errors="coerce").dropna().max())
    sorteo_base = int(_sb_raw)

    _so_raw = (
        sorteo_override
        if sorteo_override is not None
        else (diag_ml.get("sorteo_objetivo") or diag_ml.get("proximo_sorteo") or (sorteo_base + 1))
    )
    sorteo_obj = int(_so_raw)

    _fb_raw = diag_ml.get("fecha_ultimo_sorteo") or diag_ml.get("ultima_fecha_base")
    if not _fb_raw:
        _d = _cargar_csv()
        _cf = next(c for c in _d.columns if "fecha" in c.lower())
        _fb_raw = pd.to_datetime(_d[_cf], errors="coerce").dropna().max().strftime("%Y-%m-%d")
    fecha_base = str(_fb_raw)[:10]

    _dia_obj = (
        diag_ml.get("dia_objetivo")
        or diag_ml.get("dia_proximo_sorteo")
        or diag_ml.get("proximo_dia")
    )
    fecha_obj = fecha_override or _calcular_fecha_objetivo(fecha_base, _dia_obj)

    dest_dir, sem = _carpeta_destino(sorteo_obj, fecha_obj, modo)
    dest_dir.mkdir(parents=True, exist_ok=True)

    est_src = DOCS_DIR / "diagnostico_estandar.json"
    xlsx_src = DOCS_DIR / "informe_ejecutivo_ml.xlsx"
    if xlsx_src.exists():
        shutil.copy2(xlsx_src, dest_dir / f"informe_S{sorteo_obj}_{fecha_obj}.xlsx")

    pdf_src = DOCS_DIR / "informe_ejecutivo_ml.pdf"
    pdf_dst = dest_dir / f"informe_S{sorteo_obj}_{fecha_obj}.pdf"
    pdf_ok = 0
    pdf_vigente = pdf_src.exists() and (
        not est_src.exists() or pdf_src.stat().st_mtime >= est_src.stat().st_mtime
    )
    if pdf_vigente:
        shutil.copy2(pdf_src, pdf_dst)
        pdf_ok = 1

    json_dst = dest_dir / f"diagnostico_S{sorteo_obj}.json"
    shutil.copy2(DOCS_DIR / "diagnostico_estandar.json", json_dst)

    # Exportar jugadas desde MySQL solo en modo LIVE
    csv_jug_dst = dest_dir / f"jugadas_S{sorteo_obj}.csv"
    if modo == "LIVE":
        with engine.connect() as conn:
            df_j = pd.read_sql(
                text(
                    "SELECT * FROM seguimiento_sorteos "
                    "WHERE sorteo_objetivo = :s ORDER BY juego, origen, estrategia"
                ),
                conn,
                params={"s": sorteo_obj},
            )
        df_j.to_csv(csv_jug_dst, index=False)
    else:
        filas = []
        met = _extraer_metricas_estandar(est)
        filas.append({
            "sorteo_objetivo": sorteo_obj,
            "fecha_sorteo": fecha_obj,
            "modo": modo,
            "juego": "Estandar",
            "estrategia": "JUGADA_MAESTRA",
            "numeros": met["jugada_maestra"],
            "superbalota": met["superbalota"],
            "suma": met["suma"],
            "paridad": met["paridad"],
            "mayores_31": met["altos_gt31"],
        })
        pd.DataFrame(filas).to_csv(csv_jug_dst, index=False)

    met = _extraer_metricas_estandar(est)
    sha_csv = _sha256_file(CSV_HIST)
    ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    rel_dir = dest_dir.relative_to(DOCS_DIR).as_posix()
    reg = {
        "sorteo_objetivo": sorteo_obj,
        "modo": modo,
        "fecha_sorteo": fecha_obj,
        "semana_iso": sem,
        "sorteo_base": sorteo_base,
        "jugada_maestra": met["jugada_maestra"],
        "superbalota": met["superbalota"],
        "suma": met["suma"],
        "paridad": met["paridad"],
        "altos_gt31": met["altos_gt31"],
        "ruta_carpeta": rel_dir,
        "ruta_pdf": pdf_dst.relative_to(DOCS_DIR).as_posix() if pdf_ok else None,
        "ruta_json": json_dst.relative_to(DOCS_DIR).as_posix(),
        "ruta_csv_jugadas": csv_jug_dst.relative_to(DOCS_DIR).as_posix(),
        "pdf_disponible": pdf_ok,
        "sha256_csv": sha_csv,
        "generado_en": ahora,
    }

    (dest_dir / f"metadata_S{sorteo_obj}.json").write_text(
        json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _upsert_registro(engine, reg)
    print(f"OK [{modo}]: archivado #{sorteo_obj} ({fecha_obj}, {sem}) -> {rel_dir}")
    return reg


def _indexar_live_previos_mysql(engine, sorteo_actual: int) -> None:
    """Exporta CSV y registra en archivo_informes sorteos LIVE previos (#2748..)."""
    df_hist = pd.read_csv(CSV_HIST)
    col_s = next((c for c in df_hist.columns if "sorteo" in c.lower()), None)
    col_f = next((c for c in df_hist.columns if "fecha" in c.lower()), None)
    mapa_fechas: dict[int, str] = {}
    if col_s and col_f:
        df_hist["_s"] = pd.to_numeric(df_hist[col_s], errors="coerce")
        df_hist["_f"] = pd.to_datetime(df_hist[col_f], errors="coerce")
        for s_val, g in df_hist.dropna(subset=["_s", "_f"]).groupby("_s"):
            mapa_fechas[int(s_val)] = g["_f"].max().strftime("%Y-%m-%d")

    with engine.connect() as conn:
        df_all = pd.read_sql(
            text(
                "SELECT * FROM seguimiento_sorteos "
                "WHERE origen = 'ML_AUTO' AND sorteo_objetivo < :s_act "
                "ORDER BY sorteo_objetivo ASC, juego, estrategia"
            ),
            conn,
            params={"s_act": sorteo_actual},
        )
    if df_all.empty:
        return

    ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for s_obj, grupo in df_all.groupby("sorteo_objetivo"):
        s_int = int(s_obj)
        fecha_obj = mapa_fechas.get(s_int)
        if not fecha_obj:
            f_prev = mapa_fechas.get(s_int - 1)
            dia_col = grupo["dia_objetivo"].iloc[0] if "dia_objetivo" in grupo.columns else None
            fecha_obj = _calcular_fecha_objetivo(f_prev, str(dia_col) if dia_col else None) if f_prev else datetime.now().strftime("%Y-%m-%d")

        dest_dir, sem = _carpeta_destino(s_int, fecha_obj, "LIVE")
        dest_dir.mkdir(parents=True, exist_ok=True)

        csv_jug_dst = dest_dir / f"jugadas_S{s_int}.csv"
        grupo.to_csv(csv_jug_dst, index=False)

        fila_ref = grupo[grupo["juego"].astype(str).str.lower() == "baloto"].iloc[0] if (grupo["juego"].astype(str).str.lower() == "baloto").any() else grupo.iloc[0]
        resumen_json = dest_dir / f"diagnostico_S{s_int}.json"
        if not resumen_json.exists():
            resumen_json.write_text(
                json.dumps(
                    {
                        "nota": "Registro LIVE reconstruido desde MySQL (seguimiento_sorteos); PDF original no fue archivado en su fecha.",
                        "sorteo_objetivo": s_int,
                        "fecha_sorteo": fecha_obj,
                        "jugadas_ml_auto": len(grupo),
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        pdf_existente = dest_dir / f"informe_S{s_int}_{fecha_obj}.pdf"
        reg = {
            "sorteo_objetivo": s_int,
            "modo": "LIVE",
            "fecha_sorteo": fecha_obj,
            "semana_iso": sem,
            "sorteo_base": s_int - 1,
            "jugada_maestra": str(fila_ref.get("numeros")) if pd.notna(fila_ref.get("numeros")) else None,
            "superbalota": int(fila_ref.get("superbalota")) if pd.notna(fila_ref.get("superbalota")) else None,
            "suma": int(fila_ref.get("suma")) if "suma" in fila_ref and pd.notna(fila_ref.get("suma")) else None,
            "paridad": next((str(fila_ref[k]) for k in ("paridad", "pares_impares") if k in fila_ref and pd.notna(fila_ref[k])), None),
            "altos_gt31": next((int(fila_ref[k]) for k in ("mayores_31", "altos_gt31", "altos") if k in fila_ref and pd.notna(fila_ref[k])), None),
            "ruta_carpeta": dest_dir.relative_to(DOCS_DIR).as_posix(),
            "ruta_pdf": pdf_existente.relative_to(DOCS_DIR).as_posix() if pdf_existente.exists() else None,
            "ruta_json": resumen_json.relative_to(DOCS_DIR).as_posix(),
            "ruta_csv_jugadas": csv_jug_dst.relative_to(DOCS_DIR).as_posix(),
            "pdf_disponible": 1 if pdf_existente.exists() else 0,
            "sha256_csv": None,
            "generado_en": ahora,
        }
        _upsert_registro(engine, reg)
        print(f"OK [LIVE previo]: indexado #{s_int} ({fecha_obj}, {sem}) desde MySQL ({len(grupo)} filas)")


def _generar_zips_mensuales() -> list[dict]:
    PAQUETES_DIR.mkdir(parents=True, exist_ok=True)
    carpetas_por_mes: dict[str, list[Path]] = {}
    for meta in sorted(ARCHIVO_DIR.rglob("S*_*_W*_*")):
        if not meta.is_dir():
            continue
        # Nombre: S2752_2026-12-23_W52_LIVE
        partes = meta.name.split("_")
        if len(partes) >= 2 and len(partes[1]) >= 7:
            mes = partes[1][:7]
            carpetas_por_mes.setdefault(mes, []).append(meta)

    paquetes = []
    for mes, dirs in sorted(carpetas_por_mes.items(), reverse=True):
        zip_path = PAQUETES_DIR / f"ML_Millonario_{mes}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for d in dirs:
                for f in sorted(d.rglob("*")):
                    if f.is_file():
                        zf.write(f, arcname=f.relative_to(ARCHIVO_DIR).as_posix())
        tam_mb = round(zip_path.stat().st_size / (1024 * 1024), 2)
        paquetes.append({
            "mes": mes,
            "ruta": zip_path.relative_to(DOCS_DIR).as_posix(),
            "tamano_mb": tam_mb,
            "sorteos": len(dirs),
        })
        print(f"OK [ZIP]: {zip_path.name} ({tam_mb} MB, {len(dirs)} carpetas)")
    return paquetes


def _reconstruir_catalogo_y_html(engine, con_zip: bool = False) -> None:
    ARCHIVO_DIR.mkdir(parents=True, exist_ok=True)
    with engine.connect() as conn:
        df = pd.read_sql(
            text(
                "SELECT sorteo_objetivo, modo, fecha_sorteo, semana_iso, sorteo_base, "
                "jugada_maestra, superbalota, suma, paridad, altos_gt31, "
                "ruta_carpeta, ruta_pdf, ruta_json, ruta_csv_jugadas, pdf_disponible, "
                "sha256_csv, generado_en "
                "FROM archivo_informes "
                "ORDER BY sorteo_objetivo DESC, CASE modo WHEN 'LIVE' THEN 1 WHEN 'BACKTEST' THEN 2 ELSE 3 END"
            ),
            conn,
        )
    if not df.empty:
        df["fecha_sorteo"] = df["fecha_sorteo"].astype(str).replace("NaT", "")
        df["generado_en"] = df["generado_en"].astype(str)
    df.to_csv(CATALOGO_CSV, index=False)

    paquetes = _generar_zips_mensuales() if con_zip else []
    payload = {
        "generado_en": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "paquetes": paquetes,
        "registros": df.to_dict(orient="records"),
    }
    CATALOGO_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    BIBLIOTECA_HTML.write_text(BIBLIOTECA_HTML_TPL, encoding="utf-8")
    print(f"OK: catálogo actualizado ({len(df)} registros) y docs/biblioteca.html generado.")


def _ejecutar_backtest(engine, desde: str, hasta: str | None) -> None:
    pds_txt = (ROOT / "portfolio_ds.py").read_text(encoding="utf-8")
    if "MLM_NO_DB_WRITE" not in pds_txt:
        sys.exit(
            "ABORTADO POR SEGURIDAD: portfolio_ds.py aún no tiene el candado MLM_NO_DB_WRITE.\n"
            "Agrégalo antes de correr --modo backtest para evitar escribir filas simuladas en seguimiento_sorteos."
        )

    df_orig = pd.read_csv(CSV_HIST)
    col_s = next((c for c in df_orig.columns if "sorteo" in c.lower()), None)
    col_f = next((c for c in df_orig.columns if "fecha" in c.lower()), None)
    if not col_s or not col_f:
        sys.exit("No se encontraron columnas de sorteo y fecha en data/historico_baloto.csv")

    df_orig["_s"] = pd.to_numeric(df_orig[col_s], errors="coerce")
    df_orig["_f"] = pd.to_datetime(df_orig[col_f], errors="coerce")
    cols_base = [c for c in df_orig.columns if c not in ("_s", "_f")]

    dt_desde = pd.Timestamp(desde)
    dt_hasta = pd.Timestamp(hasta) if hasta else pd.Timestamp.today().normalize()
    objetivos = (
        df_orig.dropna(subset=["_s", "_f"])
        .groupby("_s")["_f"]
        .max()
        .reset_index()
    )
    objetivos = objetivos[(objetivos["_f"] >= dt_desde) & (objetivos["_f"] <= dt_hasta)].sort_values("_s")
    if objetivos.empty:
        print(f"Sin sorteos en [{desde}, {dt_hasta.date()}].")
        return

    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "MLM_NO_DB_WRITE": "1",
    })

    print(f"Se generarán {len(objetivos)} BACKTEST sin fuga de datos (< t). Respaldando estado vivo...")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        respaldados: list[tuple[Path, Path]] = []
        for f in ARCHIVOS_RESTAURABLES:
            if f.exists():
                bkp = tmp_dir / f.relative_to(ROOT).as_posix().replace("/", "__")
                shutil.copy2(f, bkp)
                respaldados.append((f, bkp))
        try:
            for _, row in objetivos.iterrows():
                s_obj = int(row["_s"])
                f_obj = row["_f"].strftime("%Y-%m-%d")
                df_trim = df_orig[df_orig["_s"] < s_obj][cols_base].copy()
                if len(df_trim) < 100:
                    print(f"Saltando #{s_obj}: histórico insuficiente ({len(df_trim)} filas).")
                    continue
                df_trim.to_csv(CSV_HIST, index=False)
                print(f"\n--- BACKTEST #{s_obj} ({f_obj}) con {len(df_trim)} filas (< #{s_obj}) ---")
                for script in (
                    "analizar_ml.py",
                    "red_neuronal_mlp.py",
                    "comparar_rf_vs_mlp.py",
                    "auditoria_profunda.py",
                    "motor_estandar_loteria.py",
                    "portfolio_ds.py",
                ):
                    subprocess.run(["uv", "run", "python", script], cwd=ROOT, env=env, check=True)
                _archivar_corrida_actual(engine, modo="BACKTEST", fecha_override=f_obj, sorteo_override=s_obj)
        finally:
            for orig, bkp in respaldados:
                shutil.copy2(bkp, orig)
            print("\nOK: estado vivo restaurado íntegramente desde respaldo temporal.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Archivador y biblioteca histórica ML.Millonario")
    parser.add_argument("--modo", choices=("live", "backtest"), default="live")
    parser.add_argument("--desde", help="Fecha inicial YYYY-MM-DD (solo backtest)")
    parser.add_argument("--hasta", help="Fecha final YYYY-MM-DD opcional (solo backtest)")
    parser.add_argument("--zip", action="store_true", help="Generar ZIP mensual en docs/archivo/paquetes/")
    args = parser.parse_args()

    engine = obtener_engine_mysql()
    _asegurar_tabla_archivo(engine)

    if args.modo == "live":
        reg_act = _archivar_corrida_actual(engine, modo="LIVE")
        _indexar_live_previos_mysql(engine, sorteo_actual=reg_act["sorteo_objetivo"])
    else:
        if not args.desde:
            sys.exit("Debes indicar --desde YYYY-MM-DD en modo backtest.")
        _ejecutar_backtest(engine, desde=args.desde, hasta=args.hasta)

    _reconstruir_catalogo_y_html(engine, con_zip=args.zip)


if __name__ == "__main__":
    main()
