"""Generador único de dictámenes ejecutivos (Opción A: 100% Baloto / 100% Revancha).

Fuente única de verdad:
- docs/diagnostico_estandar.json (jugadas, expedientes posicionales, SB y universo 01-43)
- reports/diagnostico_ml.json (métricas Walk-Forward OOS ampliadas y radar)
- docs/comparativa_rf_mlp.json (opcional: calibración Brier OOS RF/MLP/LogReg)

No mezcla Baloto y Revancha (sin 70/30, sin 55/45, sin tercera jugada).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

BASE_DIR = Path(__file__).resolve().parent
ESTANDAR_JSON_PATH = BASE_DIR / "docs" / "diagnostico_estandar.json"
COMP_JSON_PATH = BASE_DIR / "docs" / "comparativa_rf_mlp.json"

BRIER_AZAR_BALOTAS = (5.0 / 43.0) * (38.0 / 43.0)  # 0.102758...
BRIER_AZAR_SB = (1.0 / 16.0) * (15.0 / 16.0)       # 0.05859375


def _cargar_json_opcional(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _buscar_lista_int(nodo: Any, claves: tuple[str, ...]) -> list[int]:
    if isinstance(nodo, dict):
        for k, v in nodo.items():
            kl = k.lower()
            if any(c in kl for c in claves) and isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
                return [int(x) for x in v]
        for v in nodo.values():
            res = _buscar_lista_int(v, claves)
            if res:
                return res
    elif isinstance(nodo, list):
        for item in nodo:
            res = _buscar_lista_int(item, claves)
            if res:
                return res
    return []


def traducir_calibracion(
    brier: float,
    ventaja_top10: float,
    z_top10: float | None = None,
    brier_azar: float = BRIER_AZAR_BALOTAS,
    alpha_pos: bool = False,
    campana: tuple[int, int] = (82, 137),
) -> tuple[str, str]:
    """Evalúa honestamente si existe señal estadística verificable OOS (95%)."""
    delta_brier = brier - brier_azar
    hay_senal_real = (
        z_top10 is not None
        and z_top10 >= 1.96
        and delta_brier < -0.0001
        and alpha_pos
    )
    if hay_senal_real:
        return (
            "SEÑAL OOS MARGINAL (AUDITAR)",
            f"Top-10 supera el azar (+{ventaja_top10:.3f}, z={z_top10:+.2f}) y Brier ({brier:.5f}) mejora al prior uniforme ({brier_azar:.5f}). Validar persistencia en bitácora antes de asumir ventaja.",
        )
    if z_top10 is not None and z_top10 <= -1.96:
        return (
            "COMPATIBLE CON AZAR (VARIACIÓN NEGATIVA)",
            f"En evaluación OOS ampliada el Top-10 quedó por debajo del azar ({ventaja_top10:+.3f}, z={z_top10:+.2f}) y Brier ({brier:.5f}) no mejora al prior uniforme ({brier_azar:.5f}). Sin poder predictivo verificable; se aplican únicamente filtros estructurales [{campana[0]}–{campana[1]}] y anti-fechas (>31).",
        )
    detalle_z = f", z={z_top10:+.2f}" if z_top10 is not None else ""
    return (
        "COMPATIBLE CON AZAR UNIFORME",
        f"Diferencia Top-10 vs azar ({ventaja_top10:+.3f}{detalle_z}) dentro de fluctuación aleatoria normal; Brier ({brier:.5f}) vs prior uniforme ({brier_azar:.5f}). Sin ventaja predictiva demostrable: las probabilidades siguen siendo 1/15.401.568 y los filtros solo evitan combinaciones atípicas o compartidas.",
    )


def _cargar_contexto(reporte: dict[str, Any]) -> dict[str, Any]:
    est = _cargar_json_opcional(ESTANDAR_JSON_PATH)
    comp = _cargar_json_opcional(COMP_JSON_PATH)
    sorteo_base = int(
        est.get("ultimo_sorteo_base")
        or reporte.get("ultimo_sorteo_base")
        or 0
    )
    sorteo_obj = sorteo_base + 1 if sorteo_base else 0
    fecha_base = str(
        est.get("ultima_fecha_base")
        or reporte.get("fecha_ultimo_sorteo")
        or "N/D"
    )
    dia_obj = str(reporte.get("proximo_dia_objetivo") or "Próximo sorteo")
    return {
        "est": est,
        "comp": comp,
        "sorteo_base": sorteo_base,
        "sorteo_obj": sorteo_obj,
        "fecha_base": fecha_base,
        "dia_obj": dia_obj,
    }


def _extraer_info_juego(reporte: dict[str, Any], est: dict[str, Any], comp: dict[str, Any], juego: str) -> dict[str, Any]:
    data_ml = reporte.get("juegos", {}).get(juego, {})
    ev = data_ml.get("evaluacion_walk_forward", {})
    radar = data_ml.get("radar_estadistico", {})

    data_est = est.get("juegos", {}).get(juego, {})
    jm = data_est.get("jugada_maestra", {})

    numeros = [int(x) for x in jm.get("numeros", [])]
    sb = int(jm["sb"]) if "sb" in jm else None

    top10_ml = float(ev.get("promedio_aciertos_top10", 0.0))
    top10_az = float(ev.get("baseline_azar_top10", 50.0 / 43.0))
    top5_ml = float(ev.get("promedio_aciertos_top5", 0.0))
    top5_az = float(ev.get("baseline_azar_top5", 25.0 / 43.0))
    brier = float(ev.get("brier_score", BRIER_AZAR_BALOTAS))
    brier_az = float(ev.get("brier_azar_teorico", BRIER_AZAR_BALOTAS))
    z_top10 = ev.get("z_top10")
    z_top5 = ev.get("z_top5")
    z_sb = ev.get("z_sb_top3")
    ventaja_t10 = top10_ml - top10_az

    # Verificar si algún modelo en comparativa_rf_mlp superó el prior uniforme (alpha* > 0 y delta < -0.0001)
    comp_b = comp.get("juegos", {}).get(juego, {}).get("balotas", {})
    alpha_pos = False
    if isinstance(comp_b, dict):
        modelos = comp_b.get("modelos", {})
        if isinstance(modelos, dict):
            for info_m in modelos.values():
                if isinstance(info_m, dict):
                    a = float(info_m.get("alpha_shrinkage", 0.0) or 0.0)
                    d = float(info_m.get("delta_brier_cal_vs_azar", 0.0) or 0.0)
                    if a > 0.0 and d < -0.0001:
                        alpha_pos = True

    campana_raw = data_est.get("estadistica_suma", {}).get("campana_filtro", [82, 137])
    campana_tup = (int(campana_raw[0]), int(campana_raw[1]))
    estado, explicacion = traducir_calibracion(
        brier=brier,
        ventaja_top10=ventaja_t10,
        z_top10=float(z_top10) if z_top10 is not None else None,
        brier_azar=brier_az,
        alpha_pos=alpha_pos,
        campana=campana_tup,
    )

    return {
        "juego": juego,
        "n_hist": data_est.get("n_sorteos_historico", "N/D"),
        "n_eval": int(ev.get("sorteos_evaluados", 0)),
        "brier": brier,
        "brier_azar": brier_az,
        "delta_brier": brier - brier_az,
        "top5_ml": top5_ml,
        "top5_azar": top5_az,
        "z_top5": float(z_top5) if z_top5 is not None else None,
        "top10_ml": top10_ml,
        "top10_azar": top10_az,
        "z_top10": float(z_top10) if z_top10 is not None else None,
        "ventaja_t10": ventaja_t10,
        "sb_top3_pct": float(ev.get("tasa_sb_top3_pct", 0.0)),
        "sb_top3_azar_pct": float(ev.get("baseline_sb_top3_pct", 18.8)),
        "z_sb": float(z_sb) if z_sb is not None else None,
        "veredicto_ml": ev.get("veredicto_estadistico", estado),
        "estado": estado,
        "explicacion": explicacion,
        "nums": numeros,
        "sb": sb,
        "sb_alt1": jm.get("sb_alt1"),
        "sb_alt2": jm.get("sb_alt2"),
        "suma": int(jm.get("suma", sum(numeros))),
        "paridad": str(jm.get("paridad", "N/D")),
        "altos": int(jm.get("altos", sum(1 for x in numeros if x > 31))),
        "campana": [campana_tup[0], campana_tup[1]],
        "mediana_suma": data_est.get("estadistica_suma", {}).get("mediana_historica", 110),
        "top_ml": _buscar_lista_int(radar, ("ensamble", "convergencia", "top6", "top_6")),
        "racha": _buscar_lista_int(radar, ("caliente", "racha", "momentum")),
        "rezago": _buscar_lista_int(radar, ("rezag", "atras", "gap")),
        "afinidad": _buscar_lista_int(radar, ("afinidad", "dia_objetivo")),
        "expedientes_pos": data_est.get("expedientes_6_posiciones", []),
        "expediente_sb": data_est.get("expediente_superbalota", {}),
        "universo_3d": data_est.get("universo_3d", []),
    }


def generar_ficha_html(reporte: dict[str, Any]) -> str:
    ctx = _cargar_contexto(reporte)
    est, comp = ctx["est"], ctx["comp"]
    if not est.get("juegos"):
        return (
            "<div class='conclusion-box conc-neutra'>"
            "<strong>⚠️ Falta docs/diagnostico_estandar.json en formato 100%/100%.</strong> "
            "Ejecuta <code>uv run python motor_estandar_loteria.py</code> antes de generar el informe."
            "</div>"
        )

    bloques: list[str] = []
    for juego, es_principal in (("Baloto", True), ("Revancha", False)):
        info = _extraer_info_juego(reporte, est, comp, juego)
        nums_str = " - ".join(f"{n:02d}" for n in info["nums"])
        sb_str = f"{info['sb']:02d}" if info["sb"] is not None else "N/D"
        borde_css = "border:1.5px solid #ffd700;" if es_principal else "border:1px solid rgba(56,189,248,0.55);"
        badge = "🏆 OBJETIVO PRINCIPAL — 100% HISTORIAL BALOTO" if es_principal else "🎯 ANÁLISIS INDEPENDIENTE — 100% HISTORIAL REVANCHA"
        color_titulo = "#ffd700" if es_principal else "#7dd3fc"
        z10_txt = f" (z={info['z_top10']:+.2f})" if info["z_top10"] is not None else ""
        z5_txt = f" (z={info['z_top5']:+.2f})" if info["z_top5"] is not None else ""
        zsb_txt = f" (z={info['z_sb']:+.2f})" if info["z_sb"] is not None else ""

        top_str = ", ".join(f"{n:02d}" for n in info["top_ml"]) or "N/D"
        cal_str = ", ".join(f"{n:02d}" for n in info["racha"]) or "N/D"
        rez_str = ", ".join(f"{n:02d}" for n in info["rezago"]) or "N/D"

        bloques.append(
            f"<div class='conclusion-box conc-neutra' style='margin-top:10px;{borde_css}'>"
            f"<strong style='color:{color_titulo};'>{badge} (#{ctx['sorteo_obj']} {ctx['dia_obj']} | n={info['n_hist']} sorteos):</strong><br/>"
            f"• <strong>Jugada Oficial {juego} 100%:</strong> "
            f"<code style='font-size:1.05rem;color:{color_titulo};border-color:{color_titulo};'>{nums_str}</code> "
            f"+ SB <strong style='color:{color_titulo};font-size:1.05rem;'>{sb_str}</strong> "
            f"<span style='opacity:0.85;'>(Alt SB: {info['sb_alt1']:02d}, {info['sb_alt2']:02d} | Suma: <strong>{info['suma']}</strong> [{info['campana'][0]}–{info['campana'][1]}] | {info['paridad']} | &gt;31: <strong>{info['altos']}</strong>)</span><br/>"
            f"• <strong>Diagnóstico OOS ({info['n_eval']} sorteos):</strong> <strong>{info['estado']}</strong> — {info['explicacion']}<br/>"
            f"• <strong>Métricas Walk-Forward:</strong> Top-5: <strong>{info['top5_ml']:.3f}</strong> vs {info['top5_azar']:.3f}{z5_txt} | "
            f"Top-10: <strong>{info['top10_ml']:.3f}</strong> vs {info['top10_azar']:.3f}{z10_txt} | "
            f"SB Top-3: <strong>{info['sb_top3_pct']:.1f}%</strong> vs {info['sb_top3_azar_pct']:.1f}%{zsb_txt} | "
            f"Brier: <strong>{info['brier']:.5f}</strong> (azar {info['brier_azar']:.5f})<br/>"
            f"• <strong>Radar {juego}:</strong> Núcleo ML [{top_str}] | Calientes [{cal_str}] | Rezagadas [{rez_str}]"
            f"</div>"
        )

    co = est.get("coincidencias", {})
    comunes = ", ".join(f"{n:02d}" for n in co.get("balotas_en_comun", [])) or "Ninguna"
    top10_c = ", ".join(f"{n:02d}" for n in co.get("top10_en_comun", [])) or "Ninguna"
    bloques.append(
        "<div class='conclusion-box conc-neutra' style='margin-top:8px;border-style:dashed;'>"
        "<strong>🔎 Cruce Informativo (NO genera una tercera jugada):</strong> "
        f"Balotas coincidentes entre Baloto 100% y Revancha 100%: <strong>[{comunes}]</strong> "
        f"({co.get('cantidad_en_comun', 0)}/5 vs esperado por azar {co.get('solapamiento_esperado_azar', 0.581)}) | "
        f"Superbalota coincide: <strong>{'Sí' if co.get('sb_coincide') else 'No'}</strong> | "
        f"Top-10 en común: [{top10_c}].<br/>"
        "<span style='opacity:0.85;'>Baloto y Revancha son extracciones físicas independientes (matriz 5/43 + SB 1/16). Este panel es solo comparativo; no sustituye la jugada titular de Baloto 100%.</span>"
        "</div>"
    )
    return "".join(bloques)


def generar_ficha_texto(reporte: dict[str, Any]) -> str:
    ctx = _cargar_contexto(reporte)
    est, comp = ctx["est"], ctx["comp"]
    if not est.get("juegos"):
        return "ERROR: docs/diagnostico_estandar.json no contiene esquema 100%/100%. Ejecuta motor_estandar_loteria.py."

    out = [
        "=" * 82,
        f" INFORME EJECUTIVO 100%/100% INDEPENDIENTE — SORTEO #{ctx['sorteo_obj']} ({ctx['dia_obj'].upper()})",
        f" Base auditada: Sorteo #{ctx['sorteo_base']} ({ctx['fecha_base']}) | Sin mezcla 70/30 ni 55/45",
        "=" * 82,
    ]
    for juego in ("Baloto", "Revancha"):
        info = _extraer_info_juego(reporte, est, comp, juego)
        nums_str = " - ".join(f"{n:02d}" for n in info["nums"])
        sb_str = f"{info['sb']:02d}" if info["sb"] is not None else "N/D"
        tag = "OBJETIVO PRINCIPAL" if juego == "Baloto" else "ANÁLISIS APARTE"
        out.extend([
            f"[{juego.upper()} 100% — {tag}] (n={info['n_hist']} sorteos)",
            f"  Jugada Oficial : {nums_str} | SB {sb_str} (Alt: {info['sb_alt1']:02d}, {info['sb_alt2']:02d})",
            f"  Estructura     : Suma {info['suma']} [{info['campana'][0]}–{info['campana'][1]}] | Paridad {info['paridad']} | >31: {info['altos']}",
            f"  Estado OOS     : {info['estado']} (Eval: {info['n_eval']} sorteos)",
            f"  Walk-Forward   : Top-5={info['top5_ml']:.3f} ({info['top5_azar']:.3f}) | Top-10={info['top10_ml']:.3f} ({info['top10_azar']:.3f}) | Brier={info['brier']:.5f} (azar {info['brier_azar']:.5f})",
            f"  SB Top-3       : {info['sb_top3_pct']:.1f}% vs azar {info['sb_top3_azar_pct']:.1f}%",
            f"  Lectura clara  : {info['explicacion']}",
            "-" * 82,
        ])

    co = est.get("coincidencias", {})
    out.append(
        f"CRUCE INFORMATIVO (NO ES 3RA JUGADA): balotas={co.get('balotas_en_comun', [])} "
        f"({co.get('cantidad_en_comun', 0)}/5 vs azar {co.get('solapamiento_esperado_azar', 0.581)}) | "
        f"SB coincide={co.get('sb_coincide', False)} | Top-10 común={co.get('top10_en_comun', [])}"
    )
    return "\n".join(out)


def _aplicar_estilo_tabla(ws, header_row: int, ncols: int, fill_header: PatternFill, font_th: Font, borde: Border) -> None:
    for col_idx in range(1, ncols + 1):
        c = ws.cell(row=header_row, column=col_idx)
        c.fill = fill_header
        c.font = font_th
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = borde


def generar_informe_excel_formal(
    reporte: dict[str, Any], df_seg: pd.DataFrame, ruta_salida: Path
) -> Path:
    ctx = _cargar_contexto(reporte)
    est, comp = ctx["est"], ctx["comp"]

    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "1_Dictamen_100_100"

    fill_header = PatternFill("solid", fgColor="064E3B")
    fill_sub = PatternFill("solid", fgColor="022C22")
    fill_baloto = PatternFill("solid", fgColor="FEF3C7")
    fill_revancha = PatternFill("solid", fgColor="E0F2FE")
    fill_neutro = PatternFill("solid", fgColor="F3F4F6")
    fill_esmeralda = PatternFill("solid", fgColor="D1FAE5")

    font_title = Font(name="Calibri", size=13, bold=True, color="FFFFFF")
    font_sub = Font(name="Calibri", size=10, bold=True, color="FDE68A")
    font_th = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_td = Font(name="Calibri", size=10, color="111827")
    font_bold = Font(name="Calibri", size=10, bold=True, color="064E3B")

    borde = Border(
        left=Side(style="thin", color="9CA3AF"),
        right=Side(style="thin", color="9CA3AF"),
        top=Side(style="thin", color="9CA3AF"),
        bottom=Side(style="thin", color="9CA3AF"),
    )

    # --- Pestaña 1: Dictamen 100%/100% ---
    ws.merge_cells("A1:K1")
    ws["A1"] = f"DICTAMEN OFICIAL INDEPENDIENTE 100% / 100% — ML.MILLONARIO (SORTEO #{ctx['sorteo_obj']} {ctx['dia_obj'].upper()})"
    ws["A1"].fill = fill_header
    ws["A1"].font = font_title
    ws["A1"].alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 28

    ws.merge_cells("A2:K2")
    ws["A2"] = f"Base Auditada: #{ctx['sorteo_base']} ({ctx['fecha_base']}) | Sin mezcla 70/30, sin 55/45, sin 3ra jugada | Matriz 5/43 + SB 1/16"
    ws["A2"].fill = fill_sub
    ws["A2"].font = font_sub
    ws["A2"].alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[2].height = 20

    infos = {j: _extraer_info_juego(reporte, est, comp, j) for j in ("Baloto", "Revancha")}
    c_min, c_max = infos["Baloto"]["campana"]
    headers_1 = [
        "Modalidad Independiente",
        "Histórico (n)",
        "Eval OOS (n)",
        "Estado Estadístico (95%)",
        "Brier vs Azar (0.10276)",
        "Top-10 ML vs Azar (z)",
        "SB Top-3 ML vs Azar (z)",
        "Jugada Oficial (5 Balotas)",
        "Superbalota",
        "Suma",
        f"Regla [{c_min}–{c_max}]",
    ]
    ws.append([])
    ws.append(headers_1)
    _aplicar_estilo_tabla(ws, 4, len(headers_1), fill_header, font_th, borde)
    ws.row_dimensions[4].height = 28

    row_num = 5
    for juego in ("Baloto", "Revancha"):
        info = infos[juego]
        c_min_j, c_max_j = info["campana"]
        z10 = f" (z={info['z_top10']:+.2f})" if info["z_top10"] is not None else ""
        zsb = f" (z={info['z_sb']:+.2f})" if info["z_sb"] is not None else ""
        rol = "Baloto 100% (Principal)" if juego == "Baloto" else "Revancha 100% (Aparte)"
        vals = [
            rol,
            info["n_hist"],
            info["n_eval"],
            info["estado"],
            f"{info['brier']:.5f} ({info['delta_brier']:+.5f})",
            f"{info['top10_ml']:.3f} vs {info['top10_azar']:.3f}{z10}",
            f"{info['sb_top3_pct']:.1f}% vs {info['sb_top3_azar_pct']:.1f}%{zsb}",
            " - ".join(f"{n:02d}" for n in info["nums"]),
            f"{info['sb']:02d}" if info["sb"] is not None else "N/D",
            info["suma"],
            f'=IF(AND(J{row_num}>={c_min_j},J{row_num}<={c_max_j}),"EN CAMPANA","REVISAR")',
        ]
        ws.append(vals)
        fill_row = fill_baloto if juego == "Baloto" else fill_revancha
        for col_idx in range(1, len(vals) + 1):
            c = ws.cell(row=row_num, column=col_idx)
            c.font = font_bold if col_idx in (1, 8, 9, 11) else font_td
            c.fill = fill_row if col_idx in (1, 8, 9) else PatternFill("solid", fgColor="FFFFFF")
            c.border = borde
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.row_dimensions[row_num].height = 28
        row_num += 1

    # Fila informativa de cruce (no es 3ra jugada)
    co = est.get("coincidencias", {})
    ws.append([
        "Cruce Informativo (NO jugada)",
        "—",
        "—",
        "Solo comparación entre 2 juegos independientes",
        "—",
        f"Esperado azar: {co.get('solapamiento_esperado_azar', 0.581)}/5",
        f"SB coincide: {'Sí' if co.get('sb_coincide') else 'No'}",
        f"Comunes: {co.get('balotas_en_comun', [])}",
        "—",
        f"Top-10 común: {co.get('top10_en_comun', [])}",
        "NO SELLAR COMO 3RA",
    ])
    for col_idx in range(1, 12):
        c = ws.cell(row=row_num, column=col_idx)
        c.fill = fill_neutro
        c.font = Font(name="Calibri", size=9, italic=True, color="374151")
        c.border = borde
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[row_num].height = 26

    # Bloque Explicativo Simple + Rigor
    ws.append([])
    r_note = ws.max_row + 1
    ws.merge_cells(f"A{r_note}:K{r_note}")
    ws[f"A{r_note}"] = (
        "Lectura simple y rigor estadístico: Ningún modelo demuestra hoy ventaja predictiva real sobre el azar uniforme "
        "(probabilidad fija: 1 en 15.401.568 por juego). Baloto 100% y Revancha 100% se calculan por separado con sus propios datos; "
        f"los filtros de suma [{c_min}–{c_max}], paridad y mayores a 31 no predicen el sorteo, pero evitan combinaciones extremas o compartidas."
    )
    ws[f"A{r_note}"].fill = fill_esmeralda
    ws[f"A{r_note}"].font = Font(name="Calibri", size=10, color="064E3B")
    ws[f"A{r_note}"].alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[r_note].height = 38

    # --- Pestaña 2: Expedientes Posicionales + SB (separados por juego) ---
    ws_pos = wb.create_sheet(title="2_Expedientes_Posiciones")
    h_pos = [
        "Juego (100%)", "Posición", "Rango P25–P75", "Mediana Hist.", "Titular",
        "Opción 2", "Opción 3", "Score Pos.", "Prob Pos %", "MLP %", "Gap", "Racha 30s", "Justificación",
    ]
    ws_pos.append(h_pos)
    _aplicar_estilo_tabla(ws_pos, 1, len(h_pos), fill_header, font_th, borde)
    for juego in ("Baloto", "Revancha"):
        info = infos[juego]
        for exp in info["expedientes_pos"]:
            ws_pos.append([
                juego, exp.get("titulo"), exp.get("rango_cuartil_p25_p75"), exp.get("mediana_historica"),
                exp.get("numero_fijado"), exp.get("opcion_2"), exp.get("opcion_3"),
                exp.get("score_posicional"), exp.get("prob_ocupar_posicion_pct"),
                exp.get("prob_mlp_pct"), exp.get("gap_prom"), exp.get("racha_30"), exp.get("justificacion"),
            ])
        sb_e = info["expediente_sb"]
        if sb_e:
            ws_pos.append([
                juego, sb_e.get("titulo"), "[01 – 16] (1/16 = 6.25%)", "Uniforme",
                sb_e.get("numero_fijado"), sb_e.get("opcion_2"), sb_e.get("opcion_3"),
                sb_e.get("score_posicional"), 6.25, sb_e.get("prob_mlp_pct"), "Ver Tab 3", "N/A", sb_e.get("justificacion"),
            ])
    for r in range(2, ws_pos.max_row + 1):
        es_b = ws_pos.cell(row=r, column=1).value == "Baloto"
        for col_idx in range(1, len(h_pos) + 1):
            c = ws_pos.cell(row=r, column=col_idx)
            c.font = font_bold if col_idx in (1, 5) else font_td
            c.border = borde
            c.fill = fill_baloto if (col_idx == 1 and es_b) else (fill_revancha if col_idx == 1 else PatternFill("solid", fgColor="FFFFFF"))
            c.alignment = Alignment(horizontal="left" if col_idx == 13 else "center", vertical="center", wrap_text=True)

    # --- Pestaña 3: Radiografía 01-43 y Superbalota 01-16 ---
    ws_rad = wb.create_sheet(title="3_Radiografia_01_43_y_SB")
    h_rad = [
        "Juego (100%)", "Tipo", "Número", "Frec. Hist.", "Frec. %", "Esperado %",
        "Gap Actual", "Racha 30s", "MLP %", "Score Total", "Zona / Posición",
    ]
    ws_rad.append(h_rad)
    _aplicar_estilo_tabla(ws_rad, 1, len(h_rad), fill_header, font_th, borde)
    for juego in ("Baloto", "Revancha"):
        info = infos[juego]
        for u in info["universo_3d"]:
            ws_rad.append([
                juego, "Balota (01–43)", u.get("balota"), u.get("frec_hist_abs"),
                u.get("frec_hist_pct"), u.get("esperado_pct"), u.get("x_rezago"),
                u.get("y_racha30"), u.get("z_prob_mlp"), u.get("score_total"),
                f"Pos #{u.get('posicion_natural')} | {u.get('zona')}",
            ])
        for sb_item in info["expediente_sb"].get("top5_candidatos_sb", []):
            ws_rad.append([
                juego, "SB Top-5 (01–16)", sb_item.get("numero"), sb_item.get("frec_hist_abs"),
                sb_item.get("frec_hist_pct"), sb_item.get("esperado_pct"), sb_item.get("gap_actual"),
                "—", sb_item.get("prob_mlp_pct"), sb_item.get("score_posicional"),
                "Superbalota independiente",
            ])
    for r in range(2, ws_rad.max_row + 1):
        for col_idx in range(1, len(h_rad) + 1):
            c = ws_rad.cell(row=r, column=col_idx)
            c.font = font_td
            c.border = borde
            c.alignment = Alignment(horizontal="center", vertical="center")

    # --- Pestaña 4: Guía de Lectura + Bitácora MySQL ---
    ws_b = wb.create_sheet(title="4_Bitacora_y_Guia")
    cols_mysql = [
        "sorteo_objetivo", "dia_objetivo", "juego", "estrategia",
        "numeros", "superbalota", "suma", "paridad", "estado", "categoria_premio",
    ]
    cols_disp = [c for c in cols_mysql if c in df_seg.columns]
    ws_b.append([c.upper() for c in cols_disp] + ["VERIFICACIÓN"])
    _aplicar_estilo_tabla(ws_b, 1, len(cols_disp) + 1, fill_header, font_th, borde)
    for _, r in df_seg.head(60).iterrows():
        fila = [r[c] for c in cols_disp] + ["[  ] Verificado"]
        ws_b.append(fila)
        r_curr = ws_b.max_row
        for col_idx in range(1, len(fila) + 1):
            c = ws_b.cell(row=r_curr, column=col_idx)
            c.font = font_td
            c.border = borde
            c.alignment = Alignment(horizontal="center", vertical="center")
            if str(r.get("estado", "")) == "PENDIENTE":
                c.fill = fill_baloto
            elif str(r.get("estado", "")) == "AUDITADO":
                c.fill = fill_esmeralda

    for sheet in (ws, ws_pos, ws_rad, ws_b):
        sheet.page_setup.orientation = sheet.ORIENTATION_LANDSCAPE
        sheet.page_setup.paperSize = sheet.PAPERSIZE_LETTER
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.fitToWidth = 1
        sheet.page_setup.fitToHeight = 0
        for col in sheet.columns:
            max_len = max((len(str(cell.value or "")) for cell in col), default=14)
            sheet.column_dimensions[get_column_letter(col[0].column)].width = min(max(max_len + 3, 12), 46)

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    wb.save(ruta_salida)
    return ruta_salida
