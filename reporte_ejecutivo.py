import json
import re
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ==============================================================================
# PANEL DE CALIBRACION EQUILIBRADA (ENSAMBLE ESTADISTICO + RED NEURONAL MLP)
# ==============================================================================
PESOS_MODELO = {
    "ensamble_rev_base": 44.0,
    "ensamble_rev_paso": 4.5,
    "ensamble_bal_base": 36.0,
    "ensamble_bal_paso": 4.0,
    "mlp_rev_base": 38.0,
    "mlp_rev_paso": 3.5,
    "mlp_bal_base": 32.0,
    "mlp_bal_paso": 3.5,
    "interseccion_ambos": 22.0,
    "afinidad_dia": 16.0,
    "racha_caliente": 14.0,
    "rezago_presion": 10.0,
    "sb_ensamble_rev": 45.0,
    "sb_ensamble_bal": 38.0,
    "sb_mlp_rev": 36.0,
    "sb_mlp_bal": 30.0,
    "sb_mlp_paso": 6.0,
}

BG_USD_PAGE = "#051610"
BG_USD_CARD = "#09241b"
BG_USD_HEADER = "#0d3528"
BORDER_ESMERALDA = "#00c853"
TEXT_BLANCO = "#f1f5f9"
TEXT_ESMERALDA = "#00f59b"
TEXT_DORADO = "#fde047"
TEXT_RUBI = "#ff5277"

FONT_REG = "Times-Roman"
FONT_BOLD = "Times-Bold"
FONT_ITALIC = "Times-Italic"
FONT_BI = "Times-BoldItalic"

_georgia_dir = Path("/System/Library/Fonts/Supplemental")
if (_georgia_dir / "Georgia.ttf").exists():
    try:
        pdfmetrics.registerFont(TTFont("GeorgiaExec", str(_georgia_dir / "Georgia.ttf")))
        pdfmetrics.registerFont(TTFont("GeorgiaExec-Bold", str(_georgia_dir / "Georgia Bold.ttf")))
        pdfmetrics.registerFont(TTFont("GeorgiaExec-Italic", str(_georgia_dir / "Georgia Italic.ttf")))
        pdfmetrics.registerFont(TTFont("GeorgiaExec-BI", str(_georgia_dir / "Georgia Bold Italic.ttf")))
        pdfmetrics.registerFontFamily(
            "GeorgiaExec",
            normal="GeorgiaExec", bold="GeorgiaExec-Bold",
            italic="GeorgiaExec-Italic", boldItalic="GeorgiaExec-BI",
        )
        FONT_REG = "GeorgiaExec"
        FONT_BOLD = "GeorgiaExec-Bold"
        FONT_ITALIC = "GeorgiaExec-Italic"
        FONT_BI = "GeorgiaExec-BI"
    except Exception:
        pass


def _pintar_lienzo_usd(canvas, doc):
    canvas.saveState()
    ancho, alto = letter
    canvas.setFillColor(colors.HexColor(BG_USD_PAGE))
    canvas.rect(0, 0, ancho, alto, stroke=0, fill=1)
    margen = 0.32 * inch
    canvas.setStrokeColor(colors.HexColor("#114b38"))
    canvas.setLineWidth(1.0)
    canvas.rect(margen, margen, ancho - 2 * margen, alto - 2 * margen, stroke=1, fill=0)
    canvas.setFont(FONT_ITALIC, 7.8)
    canvas.setFillColor(colors.HexColor("#6ee7b7"))
    canvas.drawString(0.55 * inch, 0.42 * inch, "ML.MILLONARIO — AUDITORÍA MULTIMOTOR 360° Y DICTAMEN EJECUTIVO")
    canvas.drawRightString(ancho - 0.55 * inch, 0.42 * inch, f"Página {doc.page}")
    canvas.restoreState()


def _cargar_diagnostico_mlp() -> dict:
    ruta = Path("docs/diagnostico_mlp.json")
    if not ruta.exists():
        try:
            from red_neuronal_mlp import ejecutar_auditoria_mlp
            return ejecutar_auditoria_mlp()
        except Exception:
            return {}
    return json.loads(ruta.read_text(encoding="utf-8"))


def _buscar_lista_en_arbol(nodo, claves_objetivo: tuple[str, ...]) -> list[int]:
    """Busca recursivamente en cualquier diccionario anidado de diagnostico_ml.json."""
    if isinstance(nodo, dict):
        for k, v in nodo.items():
            k_low = str(k).lower()
            if any(c in k_low for c in claves_objetivo) and isinstance(v, list) and v:
                if all(isinstance(x, (int, float, np.integer)) for x in v):
                    return [int(x) for x in v]
            res = _buscar_lista_en_arbol(v, claves_objetivo)
            if res:
                return res
    elif isinstance(nodo, list):
        for item in nodo:
            res = _buscar_lista_en_arbol(item, claves_objetivo)
            if res:
                return res
    return []


def traducir_calibracion(brier: float, ventaja_top10: float) -> tuple[str, str]:
    if brier <= 0.11 and ventaja_top10 > 0.02:
        return (
            "VENTAJA ESTADÍSTICA ACTIVA (ESMERALDA)",
            f"Supera al azar en Walk-Forward (+{ventaja_top10:.3f} balotas/sorteo en Top-10) con error Brier {brier:.4f}.",
        )
    if brier <= 0.13:
        return (
            "CALIBRACIÓN ESTRUCTURAL ÓPTIMA (BLANCO)",
            f"Error Brier controlado ({brier:.4f}); filtra suma central [95–135] y cobertura anti-fechas (>31).",
        )
    return (
        "PRECAUCIÓN POR ALTA VARIANZA (RUBÍ)",
        f"Dispersión alta ({brier:.4f}); ejecutar únicamente combinaciones conservadoras.",
    )


def _extraer_datos_reales(reporte: dict, juego: str) -> dict:
    """Extrae recursivamente todos los vectores reales de Baloto y Revancha desde diagnostico_ml.json."""
    data = reporte["juegos"][juego]
    ev = data.get("evaluacion_walk_forward", {})
    ventaja = float(ev.get("promedio_aciertos_top10", 0)) - float(ev.get("baseline_azar_top10", 0))
    brier = float(ev.get("brier_score", 0.103))

    top_ml = _buscar_lista_en_arbol(data, ("ensamble", "convergencia", "top6", "top_6"))
    racha = _buscar_lista_en_arbol(data, ("caliente", "racha", "momentum"))
    rezago = _buscar_lista_en_arbol(data, ("rezag", "atras", "gap"))
    afinidad_dia = _buscar_lista_en_arbol(data, ("afinidad", "dia_objetivo"))
    sb_top = _buscar_lista_en_arbol(data, ("sb_top", "superbalota_top", "top_sb"))

    # Extraer Estrategia A real (números y Superbalota)
    nums, sb = [], 0
    texto_bruto = json.dumps(data, ensure_ascii=False)
    m_jug = re.search(
        r"(\d{2})\s*[-–]\s*(\d{2})\s*[-–]\s*(\d{2})\s*[-–]\s*(\d{2})\s*[-–]\s*(\d{2})[^0-9]{1,15}(\d{1,2})",
        texto_bruto,
    )
    est_a = _buscar_lista_en_arbol(data, ("numeros", "balotas"))
    if len(est_a) == 5:
        nums = est_a
    elif m_jug:
        nums = [int(m_jug.group(i)) for i in range(1, 6)]

    if sb_top:
        sb = int(sb_top[0])
    elif m_jug:
        sb = int(m_jug.group(6))
    else:
        sb = 13 if juego == "Baloto" else 3

    return {
        "brier": brier,
        "ventaja": ventaja,
        "top5_ml": float(ev.get("promedio_aciertos_top5", 0)),
        "top5_azar": float(ev.get("baseline_azar_top5", 0)),
        "top10_ml": float(ev.get("promedio_aciertos_top10", 0)),
        "top10_azar": float(ev.get("baseline_azar_top10", 0)),
        "top_ml": top_ml,
        "racha": racha,
        "rezago": rezago,
        "afinidad_dia": afinidad_dia,
        "sb_top": sb_top or [sb],
        "nums": sorted(nums),
        "sb": sb,
    }


def calcular_jugada_unica_definitiva(reporte: dict) -> dict:
    """Calcula la Jugada Única con desglose de 4 vectores por balota y 3 opciones por posición."""
    b = _extraer_datos_reales(reporte, "Baloto")
    r = _extraer_datos_reales(reporte, "Revancha")
    mlp_juegos = _cargar_diagnostico_mlp().get("juegos", {})
    b_mlp = mlp_juegos.get("Baloto", {})
    r_mlp = mlp_juegos.get("Revancha", {})

    # Desglose de puntos por motor para cada balota (01..43)
    desglose_motores: dict[int, dict[str, float]] = {
        n: {"mlp": 0.0, "ensamble": 0.0, "racha_rezago": 0.0, "afinidad_cruce": 0.0}
        for n in range(1, 44)
    }
    razones: dict[int, list[str]] = {n: [] for n in range(1, 44)}

    for idx, n in enumerate(r["top_ml"]):
        pts = max(8.0, PESOS_MODELO["ensamble_rev_base"] - idx * PESOS_MODELO["ensamble_rev_paso"])
        desglose_motores[n]["ensamble"] += pts
        razones[n].append(f"Ensamble Revancha #{idx+1} (+{pts:.0f})")

    for idx, n in enumerate(b["top_ml"]):
        pts = max(8.0, PESOS_MODELO["ensamble_bal_base"] - idx * PESOS_MODELO["ensamble_bal_paso"])
        desglose_motores[n]["ensamble"] += pts
        razones[n].append(f"Ensamble Baloto #{idx+1} (+{pts:.0f})")

    for j_nom, j_m, peso, paso in [
        ("Revancha", r_mlp, PESOS_MODELO["mlp_rev_base"], PESOS_MODELO["mlp_rev_paso"]),
        ("Baloto", b_mlp, PESOS_MODELO["mlp_bal_base"], PESOS_MODELO["mlp_bal_paso"]),
    ]:
        for idx, n in enumerate(j_m.get("top10_prediccion", [])[:7]):
            n_int = int(n)
            pts = max(6.0, peso - idx * paso)
            desglose_motores[n_int]["mlp"] += pts
            prob_p = j_m.get("probabilidades_balotas_pct", {}).get(str(n_int), 0)
            razones[n_int].append(f"MLP {j_nom} {prob_p}% (+{pts:.0f})")

    for n in set(b["nums"]) & set(r["nums"]):
        pts = PESOS_MODELO["interseccion_ambos"]
        desglose_motores[n]["afinidad_cruce"] += pts
        razones[n].append(f"Cruce Estrategia A (+{pts:.0f})")

    for n in set(b["afinidad_dia"]) | set(r["afinidad_dia"]):
        pts = PESOS_MODELO["afinidad_dia"]
        desglose_motores[n]["afinidad_cruce"] += pts
        razones[n].append(f"Afinidad {reporte['proximo_dia_objetivo']} (+{pts:.0f})")

    for n in set(b["racha"][:4]) | set(r["racha"][:4]):
        pts = PESOS_MODELO["racha_caliente"]
        desglose_motores[n]["racha_rezago"] += pts
        razones[n].append(f"Racha 30s (+{pts:.0f})")

    for n in set(b["rezago"][:3]) | set(r["rezago"][:3]):
        pts = PESOS_MODELO["rezago_presion"]
        desglose_motores[n]["racha_rezago"] += pts
        razones[n].append(f"Presión Rezago (+{pts:.0f})")

    puntajes = {n: round(sum(v.values()), 1) for n, v in desglose_motores.items()}
    ranking = sorted(puntajes.items(), key=lambda x: x[1], reverse=True)
    candidatos = [n for n, _ in ranking[:14]]

    mejor_combo = None
    mejor_score = -1.0
    for combo in combinations(candidatos, 5):
        c_ord = sorted(combo)
        suma = sum(c_ord)
        pares = sum(1 for x in c_ord if x % 2 == 0)
        altos = sum(1 for x in c_ord if x > 31)
        if 95 <= suma <= 135 and pares in (2, 3) and altos >= 2:
            sc = sum(puntajes[x] for x in c_ord) - abs(suma - 118) * 0.35
            if sc > mejor_score:
                mejor_score = sc
                mejor_combo = c_ord

    if not mejor_combo:
        mejor_combo = sorted(candidatos[:5])

    # Reservas disponibles ordenadas por puntaje para asignar Opción 2 y Opción 3 por rango numérico
    reservas = [n for n, _ in ranking[:15] if n not in mejor_combo]

    # Superbalota Unificada (Ensamble Top-3 + MLP Superbalota)
    sb_scores: dict[int, float] = {s: 0.0 for s in range(1, 17)}
    sb_razones: dict[int, list[str]] = {s: [] for s in range(1, 17)}

    for idx, s_val in enumerate(r["sb_top"][:3]):
        pts = PESOS_MODELO["sb_ensamble_rev"] - idx * 10.0
        sb_scores[s_val] += pts
        sb_razones[s_val].append(f"Ensamble SB Revancha #{idx+1} (+{pts:.0f})")

    for idx, s_val in enumerate(b["sb_top"][:3]):
        pts = PESOS_MODELO["sb_ensamble_bal"] - idx * 9.0
        sb_scores[s_val] += pts
        sb_razones[s_val].append(f"Ensamble SB Baloto #{idx+1} (+{pts:.0f})")

    for j_nom, j_m, peso_sb in [
        ("Revancha", r_mlp, PESOS_MODELO["sb_mlp_rev"]),
        ("Baloto", b_mlp, PESOS_MODELO["sb_mlp_bal"]),
    ]:
        for idx, s_val in enumerate(j_m.get("sb_top4_prediccion", [])[:3]):
            s_int = int(s_val)
            pts_s = max(6.0, peso_sb - idx * PESOS_MODELO["sb_mlp_paso"])
            sb_scores[s_int] += pts_s
            p_sb = j_m.get("probabilidades_sb_pct", {}).get(str(s_int), 0)
            sb_razones[s_int].append(f"MLP SB {j_nom} {p_sb}% (+{pts_s:.0f})")

    ranking_sb = sorted(sb_scores.items(), key=lambda x: x[1], reverse=True)
    sb_unica = ranking_sb[0][0]
    sb_alt1 = ranking_sb[1][0]
    sb_alt2 = ranking_sb[2][0]

    desglose_5 = []
    for pos, n in enumerate(mejor_combo, 1):
        # Buscar 2 reservas cercanas en rango numérico para ofrecer reemplazos equilibrados
        cercanas = sorted(reservas, key=lambda x: (abs(x - n), -puntajes[x]))
        alt_1 = cercanas[0] if len(cercanas) > 0 else n
        alt_2 = cercanas[1] if len(cercanas) > 1 else n
        p_bal = b_mlp.get("probabilidades_balotas_pct", {}).get(str(n), 0)
        p_rev = r_mlp.get("probabilidades_balotas_pct", {}).get(str(n), 0)
        desglose_5.append({
            "posicion": f"Balota #{pos}",
            "numero": n,
            "opcion_2": alt_1,
            "opcion_3": alt_2,
            "score_total": puntajes[n],
            "vectores": desglose_motores[n],
            "prob_mlp_bal": p_bal,
            "prob_mlp_rev": p_rev,
            "justificacion": " | ".join(razones[n][:4]) or "Equilibrio estructural",
        })

    return {
        "numeros": mejor_combo,
        "sb": sb_unica,
        "sb_alt1": sb_alt1,
        "sb_alt2": sb_alt2,
        "sb_score": round(sb_scores[sb_unica], 1),
        "sb_justificacion": " | ".join(sb_razones[sb_unica][:4]),
        "suma": sum(mejor_combo),
        "paridad": f"{sum(1 for x in mejor_combo if x % 2 == 0)}P/{sum(1 for x in mejor_combo if x % 2 != 0)}I",
        "altos": sum(1 for x in mejor_combo if x > 31),
        "desglose_posiciones": desglose_5,
        "ranking_top12": [(n, puntajes[n], " | ".join(razones[n][:3])) for n, _ in ranking[:12]],
    }


def construir_figura_anatomia_balotas(unica: dict) -> go.Figure:
    """Gráfica apilada de aporte por motor matemático para las 5 balotas + Superbalota."""
    etiquetas = [f"Pos {i+1}: #{d['numero']:02d}" for i, d in enumerate(unica["desglose_posiciones"])]
    v_mlp = [d["vectores"]["mlp"] for d in unica["desglose_posiciones"]]
    v_ens = [d["vectores"]["ensamble"] for d in unica["desglose_posiciones"]]
    v_rr = [d["vectores"]["racha_rezago"] for d in unica["desglose_posiciones"]]
    v_af = [d["vectores"]["afinidad_cruce"] for d in unica["desglose_posiciones"]]

    fig = go.Figure(data=[
        go.Bar(name="Red Neuronal MLP", x=etiquetas, y=v_mlp, marker_color="#38bdf8"),
        go.Bar(name="Ensamble Estadístico", x=etiquetas, y=v_ens, marker_color="#00f59b"),
        go.Bar(name="Racha 30s & Rezago", x=etiquetas, y=v_rr, marker_color="#fde047"),
        go.Bar(name="Afinidad Día & Cruce", x=etiquetas, y=v_af, marker_color="#a78bfa"),
    ])
    fig.update_layout(
        barmode="stack",
        title="Anatomía Multimotor: Descomposición de Puntaje por Cada Balota Elegida",
        yaxis_title="Puntaje Ponderado Acumulado",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def generar_ficha_html(reporte: dict) -> str:
    sorteo_obj = int(reporte["ultimo_sorteo_base"]) + 1
    dia_obj = reporte["proximo_dia_objetivo"]
    bloques = []
    for juego in ["Baloto", "Revancha"]:
        info = _extraer_datos_reales(reporte, juego)
        estado, exp = traducir_calibracion(info["brier"], info["ventaja"])
        nums_a = " - ".join(f"{n:02d}" for n in info["nums"])
        bloques.append(
            f"<div class='conclusion-box conc-neutra' style='margin-top:8px;'>"
            f"<strong>📋 Análisis Individual {juego} (#{sorteo_obj} {dia_obj}):</strong> {estado}<br/>"
            f"• <strong>Lectura:</strong> {exp}<br/>"
            f"• <strong>Ensamble Líder:</strong> {info['top_ml']} | <strong>Racha:</strong> {info['racha']} | <strong>Afinidad {dia_obj}:</strong> {info['afinidad_dia']}<br/>"
            f"• <strong>Estrategia A ({dia_obj}):</strong> <code>{nums_a}</code> + SB <strong>{info['sb']:02d}</strong> (Top-3 SB: {info['sb_top']})"
            f"</div>"
        )

    mlp_juegos = _cargar_diagnostico_mlp().get("juegos", {})
    if mlp_juegos:
        b_m, r_m = mlp_juegos.get("Baloto", {}), mlp_juegos.get("Revancha", {})
        bloques.append(
            f"<div class='conclusion-box conc-neutra' style='margin-top:8px;border-left:4px solid #38bdf8;'>"
            f"<strong>🧠 Red Neuronal Dual Separada (Balotas 32x16 + Superbalota 16x8):</strong><br/>"
            f"• <strong>Baloto MLP:</strong> Brier <strong>{b_m.get('brier_score')}</strong> | Top-10 WF: <strong>{b_m.get('top10_aciertos_wf')}</strong> | Top-5: <strong>{b_m.get('top10_prediccion', [])[:5]}</strong> | SB MLP: <strong>{b_m.get('sb_top4_prediccion', [])[:3]}</strong><br/>"
            f"• <strong>Revancha MLP:</strong> Brier <strong>{r_m.get('brier_score')}</strong> | Top-10 WF: <strong>{r_m.get('top10_aciertos_wf')}</strong> | Top-5: <strong>{r_m.get('top10_prediccion', [])[:5]}</strong> | SB MLP: <strong>{r_m.get('sb_top4_prediccion', [])[:3]}</strong>"
            f"</div>"
        )

    unica = calcular_jugada_unica_definitiva(reporte)
    nums_u = " - ".join(f"{n:02d}" for n in unica["numeros"])
    filas_tabla = "".join(
        f"<tr>"
        f"<td style='padding:6px;border-bottom:1px solid #14532d;'><strong>{d['posicion']}</strong></td>"
        f"<td style='padding:6px;border-bottom:1px solid #14532d;color:#00f59b;font-weight:700;'>#{d['numero']:02d} ({d['score_total']} pts)</td>"
        f"<td style='padding:6px;border-bottom:1px solid #14532d;color:#fde047;'>Op.2: #{d['opcion_2']:02d} | Op.3: #{d['opcion_3']:02d}</td>"
        f"<td style='padding:6px;border-bottom:1px solid #14532d;'>Bal {d['prob_mlp_bal']}% / Rev {d['prob_mlp_rev']}%</td>"
        f"<td style='padding:6px;border-bottom:1px solid #14532d;'>{d['justificacion']}</td>"
        f"</tr>"
        for d in unica["desglose_posiciones"]
    )
    filas_tabla += (
        f"<tr>"
        f"<td style='padding:6px;'><strong>Superbalota</strong></td>"
        f"<td style='padding:6px;color:#fde047;font-weight:700;'>#{unica['sb']:02d} ({unica['sb_score']} pts)</td>"
        f"<td style='padding:6px;color:#00f59b;'>Op.2: #{unica['sb_alt1']:02d} | Op.3: #{unica['sb_alt2']:02d}</td>"
        f"<td style='padding:6px;'>Control Máx. 01–16</td>"
        f"<td style='padding:6px;'>{unica['sb_justificacion']}</td>"
        f"</tr>"
    )

    fig_anat = construir_figura_anatomia_balotas(unica)
    fig_anat.update_layout(
        paper_bgcolor="rgba(5,22,16,0.9)", plot_bgcolor="rgba(9,36,27,0.95)",
        font=dict(color="#f1f5f9"), height=300, margin=dict(l=40, r=20, t=45, b=35),
    )
    html_graf = fig_anat.to_html(full_html=False, include_plotlyjs=False)

    bloques.append(
        f"<div class='conclusion-box conc-esmeralda' style='margin-top:10px;border:1.5px solid #ffd700;'>"
        f"<strong style='color:#ffd700;'>🏆 3. DICTAMEN DEFINITIVO Y AUDITORÍA 360° POR POSICIÓN — SORTEO #{sorteo_obj} ({dia_obj.upper()}):</strong><br/>"
        f"• <strong>Jugada Única Titular (Opción 1):</strong> <code style='font-size:1.05rem;border-color:#ffd700;color:#ffd700;'>{nums_u}</code> + SB <strong style='color:#ffd700;font-size:1.05rem;'>{unica['sb']:02d}</strong> "
        f"(Suma: <strong>{unica['suma']}</strong> | Paridad: <strong>{unica['paridad']}</strong> | &gt;31: <strong>{unica['altos']}</strong>)<br/>"
        f"<div style='overflow-x:auto;margin-top:8px;'>"
        f"<table style='width:100%;border-collapse:collapse;font-size:0.83rem;text-align:left;'>"
        f"<thead><tr style='background:#0d3528;color:#00f59b;'>"
        f"<th style='padding:6px;'>Posición</th><th style='padding:6px;'>Titular (Op. 1)</th><th style='padding:6px;'>Reservas (Op. 2 / Op. 3)</th><th style='padding:6px;'>Prob. Neuronal</th><th style='padding:6px;'>Justificación Multimotor</th>"
        f"</tr></thead><tbody>{filas_tabla}</tbody></table></div>"
        f"<div style='margin-top:10px;'>{html_graf}</div>"
        f"</div>"
    )
    return "".join(bloques)


def generar_ficha_texto(reporte: dict) -> str:
    sorteo_base = int(reporte["ultimo_sorteo_base"])
    sorteo_obj = sorteo_base + 1
    dia_obj = reporte["proximo_dia_objetivo"]
    unica = calcular_jugada_unica_definitiva(reporte)
    nums_u = " - ".join(f"{n:02d}" for n in unica["numeros"])
    out = [
        "==========================================================================",
        f" AUDITORÍA MULTIMOTOR 360° Y JUGADA ÚNICA — SORTEO #{sorteo_obj} ({dia_obj.upper()})",
        f" Base auditada: Sorteo #{sorteo_base} ({reporte['fecha_ultimo_sorteo']})",
        "==========================================================================",
        f"🏆 JUGADA ÚNICA TITULAR: {nums_u} | SB {unica['sb']:02d} (Suma {unica['suma']}, {unica['paridad']})",
    ]
    for d in unica["desglose_posiciones"]:
        out.append(
            f"  • {d['posicion']} -> Titular #{d['numero']:02d} ({d['score_total']} pts) | "
            f"Alternativas: #{d['opcion_2']:02d} / #{d['opcion_3']:02d} | {d['justificacion']}"
        )
    out.append(
        f"  • Superbalota -> Titular #{unica['sb']:02d} ({unica['sb_score']} pts) | "
        f"Alternativas: #{unica['sb_alt1']:02d} / #{unica['sb_alt2']:02d} | {unica['sb_justificacion']}"
    )
    return chr(10).join(out)


def exportar_imagenes_figuras(figs: dict, unica: dict, carpeta_tmp: Path) -> dict[str, Path]:
    carpeta_tmp.mkdir(parents=True, exist_ok=True)
    rutas: dict[str, Path] = {}
    figs_all = dict(figs or {})
    figs_all["slots"] = construir_figura_anatomia_balotas(unica)

    for clave, fig in figs_all.items():
        if fig is None:
            continue
        fig_pdf = fig.to_dict()
        fig_pdf["layout"]["paper_bgcolor"] = BG_USD_PAGE
        fig_pdf["layout"]["plot_bgcolor"] = BG_USD_CARD
        fig_pdf["layout"]["font"] = {"color": TEXT_BLANCO, "family": "Georgia, Times New Roman, serif"}
        fig_pdf["layout"]["margin"] = {"l": 45, "r": 25, "t": 44, "b": 40}
        f_obj = go.Figure(fig_pdf)
        out_png = carpeta_tmp / f"grafica_{clave}.png"
        f_obj.write_image(str(out_png), width=760, height=310, scale=2)
        rutas[clave] = out_png
    return rutas


def generar_informe_ejecutivo_pdf(
    reporte: dict,
    df_seg: pd.DataFrame,
    ruta_pdf: Path,
    figs: dict | None = None,
) -> Path:
    ruta_pdf.parent.mkdir(parents=True, exist_ok=True)
    unica = calcular_jugada_unica_definitiva(reporte)
    carpeta_imgs = ruta_pdf.parent / "_tmp_pdf_charts"
    rutas_png = exportar_imagenes_figuras(figs or {}, unica, carpeta_imgs)

    doc = SimpleDocTemplate(
        str(ruta_pdf), pagesize=letter,
        leftMargin=0.55 * inch, rightMargin=0.55 * inch,
        topMargin=0.52 * inch, bottomMargin=0.58 * inch,
    )
    styles = getSampleStyleSheet()
    st_titulo = ParagraphStyle("TitExec", parent=styles["Heading1"], fontName=FONT_ITALIC, fontSize=14.5, textColor=colors.HexColor(TEXT_ESMERALDA), spaceAfter=3)
    st_titulo_oro = ParagraphStyle("TitOro", parent=styles["Heading1"], fontName=FONT_ITALIC, fontSize=14, textColor=colors.HexColor(TEXT_DORADO), spaceAfter=3)
    st_sub = ParagraphStyle("SubExec", parent=styles["Normal"], fontName=FONT_REG, fontSize=9.2, textColor=colors.HexColor("#d1fae5"), spaceAfter=4)
    st_h2 = ParagraphStyle("H2Exec", parent=styles["Heading2"], fontName=FONT_ITALIC, fontSize=11, textColor=colors.HexColor(TEXT_ESMERALDA), backColor=colors.HexColor(BG_USD_HEADER), borderColor=colors.HexColor("#14532d"), borderWidth=0.8, borderPadding=(5, 7, 5, 7), spaceBefore=10, spaceAfter=6)
    st_body = ParagraphStyle("BodyExec", parent=styles["Normal"], fontName=FONT_REG, fontSize=9.1, leading=13.2, textColor=colors.HexColor(TEXT_BLANCO), spaceAfter=5)
    st_eje = ParagraphStyle("EjeExec", parent=styles["Normal"], fontName=FONT_ITALIC, fontSize=8.8, leading=12.8, textColor=colors.HexColor("#e5e7eb"), backColor=colors.HexColor(BG_USD_CARD), borderColor=colors.HexColor("#134e4a"), borderWidth=0.6, borderPadding=(6, 8, 6, 8), spaceAfter=8)

    sorteo_base = int(reporte["ultimo_sorteo_base"])
    sorteo_obj = sorteo_base + 1
    dia_obj = reporte["proximo_dia_objetivo"]
    nums_u = " - ".join(f"{n:02d}" for n in unica["numeros"])

    story = []
    banner = Table(
        [
            [Paragraph(f"BOLETÍN TÉCNICO Y AUDITORÍA MULTIMOTOR 360° — SORTEO #{sorteo_obj} ({dia_obj.upper()})", st_titulo)],
            [Paragraph(f"Fusión Ensamble Estadístico + Red Neuronal Dual | Corte Base: #{sorteo_base} ({reporte['fecha_ultimo_sorteo']})", st_sub)],
        ],
        colWidths=[7.3 * inch],
    )
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(BG_USD_CARD)), ("BOX", (0, 0), (-1, -1), 1.4, colors.HexColor(BORDER_ESMERALDA)), ("PADDING", (0, 0), (-1, -1), 8)]))
    story.append(banner)

    # BLOQUE I: ANATOMÍA MULTIMOTOR Y 3 OPCIONES POR POSICIÓN
    story.append(Paragraph("I. AUDITORÍA INDIVIDUAL POR POSICIÓN: TITULAR Y ALTERNATIVAS (BALOTAS 1 A 5 + SB)", st_h2))
    if "slots" in rutas_png and rutas_png["slots"].exists():
        story.append(Image(str(rutas_png["slots"]), width=7.1 * inch, height=2.85 * inch))

    filas_des = [[
        Paragraph("<b>Posición</b>", st_body),
        Paragraph("<b>Titular (Op.1)</b>", st_body),
        Paragraph("<b>Reservas (Op.2 / 3)</b>", st_body),
        Paragraph("<b>MLP (Bal/Rev)</b>", st_body),
        Paragraph("<b>Justificación Multimotor</b>", st_body),
    ]]
    for d in unica["desglose_posiciones"]:
        filas_des.append([
            Paragraph(d["posicion"], st_body),
            Paragraph(f"<font color='{TEXT_ESMERALDA}'><b>#{d['numero']:02d}</b></font> ({d['score_total']})", st_body),
            Paragraph(f"#{d['opcion_2']:02d} / #{d['opcion_3']:02d}", st_body),
            Paragraph(f"{d['prob_mlp_bal']}% / {d['prob_mlp_rev']}%", st_body),
            Paragraph(d["justificacion"], st_body),
        ])
    filas_des.append([
        Paragraph("<b>Superbalota</b>", st_body),
        Paragraph(f"<font color='{TEXT_DORADO}'><b>#{unica['sb']:02d}</b></font> ({unica['sb_score']})", st_body),
        Paragraph(f"#{unica['sb_alt1']:02d} / #{unica['sb_alt2']:02d}", st_body),
        Paragraph("Control 01–16", st_body),
        Paragraph(unica["sb_justificacion"], st_body),
    ])
    t_des = Table(filas_des, colWidths=[0.9 * inch, 1.05 * inch, 1.05 * inch, 1.15 * inch, 3.15 * inch])
    t_des.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(BG_USD_HEADER)), ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor(BG_USD_CARD)), ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#14532d")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("PADDING", (0, 0), (-1, -1), 5)]))
    story.append(t_des)

    # BLOQUE II: GUÍA DE GRÁFICAS Y EJES X e Y
    story.append(Paragraph("II. INTERPRETACIÓN VISUAL POR EJES (X e Y)", st_h2))
    guia_graficas = [
        ("quad", "1. Matriz BI: Momentum vs. Rezago", "Eje X: Sorteos sin salir (atraso).", "Eje Y: Salidas en los últimos 30 sorteos.", "Identifica balotas con equilibrio entre racha caliente y presión por atraso."),
        ("dist", "2. Distribución de Sumas [95 – 135]", "Eje X: Suma total de las 5 balotas.", "Eje Y: Cantidad de sorteos históricos.", "Valida que la jugada caiga en la campana donde ocurre el 68% de ganadores."),
        ("wf", "3. Validación Walk-Forward (ML vs. Azar)", "Eje X: Nivel Top-5 y Top-10 por juego.", "Eje Y: Promedio real de aciertos por sorteo.", "Comprueba qué modalidad supera al azar fuera de muestra."),
        ("trend", "4. Evolución de Auditoría MySQL (#2738–#2747)", "Eje X: Sorteos oficiales auditados.", "Eje Y: Balotas acertadas por sorteo (0 a 5).", "Audita el desempeño real sorteo tras sorteo antes de jugar hoy."),
    ]
    for clave_g, titulo_g, eje_x, eje_y, lectura_g in guia_graficas:
        story.append(Paragraph(f"<font color='{TEXT_DORADO}'><b>{titulo_g}</b></font>", st_body))
        if clave_g in rutas_png and rutas_png[clave_g].exists():
            story.append(Image(str(rutas_png[clave_g]), width=7.1 * inch, height=2.85 * inch))
        story.append(Paragraph(f"• {eje_x} | {eje_y}<br/>• <b>Lectura:</b> {lectura_g}", st_eje))

    story.append(PageBreak())

    # BLOQUE III: DICTAMEN DEFINITIVO
    story.append(Paragraph("III. DICTAMEN DEFINITIVO PARA SELLAR HOY", st_h2))
    caja_final = Table(
        [
            [Paragraph(f"COMBINACIÓN ÚNICA UNIFICADA — SORTEO #{sorteo_obj} ({dia_obj.upper()})", st_titulo)],
            [Paragraph(f"{nums_u}   |   SUPERBALOTA: {unica['sb']:02d}", st_titulo_oro)],
            [Paragraph(f"Suma: {unica['suma']} [95–135] • Paridad: {unica['paridad']} • Cobertura >31: {unica['altos']} balotas", st_sub)],
        ],
        colWidths=[7.3 * inch],
    )
    caja_final.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(BG_USD_HEADER)), ("BOX", (0, 0), (-1, -1), 1.8, colors.HexColor(TEXT_DORADO)), ("PADDING", (0, 0), (-1, -1), 9)]))
    story.append(caja_final)

    doc.build(story, onFirstPage=_pintar_lienzo_usd, onLaterPages=_pintar_lienzo_usd)
    for img_p in rutas_png.values():
        if img_p.exists():
            img_p.unlink()
    if carpeta_imgs.exists():
        try:
            carpeta_imgs.rmdir()
        except OSError:
            pass
    return ruta_pdf


if __name__ == "__main__":
    rep = json.loads(Path("reports/diagnostico_ml.json").read_text(encoding="utf-8"))
    res = calcular_jugada_unica_definitiva(rep)
    nums, sb, suma, par = res["numeros"], res["sb"], res["suma"], res["paridad"]
    print("=" * 84)
    print(f"JUGADA UNICA MULTIMOTOR: {nums} | SB: {sb:02d} (Alternativas SB: {res['sb_alt1']:02d}, {res['sb_alt2']:02d}) | Suma {suma} ({par})")
    print("=" * 84)
    for d in res["desglose_posiciones"]:
        print(f"  {d['posicion']} -> Titular #{d['numero']:02d} ({d['score_total']} pts) | Op.2: #{d['opcion_2']:02d} | Op.3: #{d['opcion_3']:02d} | {d['justificacion']}")
    print("-" * 84)
    print(f"  Superbalota -> Titular #{sb:02d} ({res['sb_score']} pts) | Op.2: #{res['sb_alt1']:02d} | Op.3: #{res['sb_alt2']:02d} | {res['sb_justificacion']}")
