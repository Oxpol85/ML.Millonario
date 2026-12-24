import json
import math
from html import escape as html_esc
from pathlib import Path
from xml.sax.saxutils import escape as xml_esc

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from motor_estandar_loteria import ejecutar_motor_estandar

# ==============================================================================
# SISTEMA VISUAL EJECUTIVO (TEMA CLARO EDITORIAL — ALTA LEGIBILIDAD)
# ==============================================================================
C_NAVY = "#0F2942"        # Encabezados primarios y tablas
C_NAVY_SOFT = "#1E3A5F"   # Subencabezados
C_BLUE = "#2563EB"        # Baloto / serie primaria
C_BLUE_BG = "#EFF6FF"     # Fondo suave azul
C_TEAL = "#0F766E"        # Revancha / calibrado positivo
C_TEAL_BG = "#F0FDFA"     # Fondo suave verde petróleo
C_AMBER = "#B45309"       # Balota fijada / titular
C_AMBER_BAR = "#D97706"   # Barra destacada en gráficas
C_AMBER_BG = "#FEF3C7"    # Insignia suave ámbar
C_RED = "#B91C1C"         # Sobreajuste / alerta fuera de banda
C_RED_BG = "#FEF2F2"      # Fondo suave alerta
C_INK = "#0F172A"         # Títulos oscuros
C_BODY = "#334155"        # Texto cuerpo
C_MUTED = "#64748B"       # Leyendas, notas, ejes
C_BORDER = "#CBD5E1"      # Bordes nítidos
C_BORDER_LIGHT = "#E2E8F0"
C_CARD = "#F8FAFC"        # Tarjetas claras
C_ZEBRA = "#F1F5F9"       # Filas alternadas
C_WHITE = "#FFFFFF"

FONT_FAMILY_PLOT = "Arial, Helvetica, sans-serif"
FONT_REG = "Helvetica"
FONT_BOLD = "Helvetica-Bold"
FONT_ITALIC = "Helvetica-Oblique"
FONT_BI = "Helvetica-BoldOblique"


def _registrar_fuente_editorial() -> None:
    """Registra Arial (macOS) para soporte limpio de tildes, signos y estilo sans-serif moderno."""
    global FONT_REG, FONT_BOLD, FONT_ITALIC, FONT_BI
    rutas_candidatas = [
        (
            "ArialExec",
            Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
            Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
            Path("/System/Library/Fonts/Supplemental/Arial Italic.ttf"),
            Path("/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf"),
        ),
        (
            "VerdanaExec",
            Path("/System/Library/Fonts/Supplemental/Verdana.ttf"),
            Path("/System/Library/Fonts/Supplemental/Verdana Bold.ttf"),
            Path("/System/Library/Fonts/Supplemental/Verdana Italic.ttf"),
            Path("/System/Library/Fonts/Supplemental/Verdana Bold Italic.ttf"),
        ),
    ]
    for fam, p_reg, p_b, p_i, p_bi in rutas_candidatas:
        if all(p.exists() for p in (p_reg, p_b, p_i, p_bi)):
            try:
                pdfmetrics.registerFont(TTFont(fam, str(p_reg)))
                pdfmetrics.registerFont(TTFont(f"{fam}-Bold", str(p_b)))
                pdfmetrics.registerFont(TTFont(f"{fam}-Italic", str(p_i)))
                pdfmetrics.registerFont(TTFont(f"{fam}-BI", str(p_bi)))
                pdfmetrics.registerFontFamily(
                    fam,
                    normal=fam,
                    bold=f"{fam}-Bold",
                    italic=f"{fam}-Italic",
                    boldItalic=f"{fam}-BI",
                )
                FONT_REG = fam
                FONT_BOLD = f"{fam}-Bold"
                FONT_ITALIC = f"{fam}-Italic"
                FONT_BI = f"{fam}-BI"
                return
            except Exception:
                continue


_registrar_fuente_editorial()

TRADUCCION_VARS_RF = {
    "f_hist": "Frecuencia acumulada (f_hist)",
    "b_norm": "Número normalizado (b_norm)",
    "gap_cap60": "Rezago tope 60s (gap)",
    "acel_2_deriv": "2da derivada / aceleración",
    "vel_1_deriv": "1ra derivada / velocidad",
    "prev_std": "Desv. estándar sorteo ant.",
    "prev_suma": "Suma sorteo anterior",
    "prev_media": "Media sorteo anterior",
    "prev_rango": "Rango sorteo anterior",
    "prev_min": "Mínimo sorteo anterior",
    "prev_max": "Máximo sorteo anterior",
    "prev_mediana": "Mediana sorteo anterior",
    "prev_sb": "Superbalota anterior",
    "prev_sb_par": "Paridad SB anterior",
    "f10": "Frecuencia últimos 10s",
    "f30": "Frecuencia últimos 30s",
    "f60": "Frecuencia últimos 60s",
    "dia_semana": "Día de la semana",
    "mes": "Mes del sorteo",
    "anio": "Año del sorteo",
    "paridad": "Paridad de la balota",
    "zona_alta": "Zona alta (>31)",
}


def _esc(val: object) -> str:
    return xml_esc(str(val))


def _cargar_json_con_respaldo(ruta: Path, modulo_fallback: str | None = None) -> dict | None:
    if not ruta.exists() and modulo_fallback:
        try:
            mod = __import__(modulo_fallback)
            if hasattr(mod, "main"):
                mod.main()
        except Exception:
            pass
    if ruta.exists():
        try:
            return json.loads(ruta.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _cargar_auditoria_profunda() -> dict | None:
    return _cargar_json_con_respaldo(Path("docs/auditoria_profunda.json"), "auditoria_profunda")


def _cargar_comparativa_rf_mlp() -> dict | None:
    return _cargar_json_con_respaldo(Path("docs/comparativa_rf_mlp.json"), "comparar_rf_vs_mlp")


def _aplicar_estilo_plotly(fig: go.Figure, titulo: str = "", h: int = 300, margins: dict | None = None) -> go.Figure:
    m = margins or dict(l=52, r=28, t=54 if titulo else 34, b=52)
    fig.update_layout(
        title=dict(
            text=titulo,
            x=0.01,
            xanchor="left",
            y=0.96,
            yanchor="top",
            font=dict(family=FONT_FAMILY_PLOT, size=12.5, color=C_NAVY),
        ) if titulo else None,
        font=dict(family=FONT_FAMILY_PLOT, size=9.5, color=C_BODY),
        paper_bgcolor=C_WHITE,
        plot_bgcolor=C_CARD,
        margin=m,
        height=h,
    )
    return fig


def _repeler_etiquetas(puntos: list[tuple[float, float, str]], xmin: float, xmax: float, ymin: float, ymax: float) -> list[tuple[float, float]]:
    """Calcula desplazamientos (x_lbl, y_lbl) separados para evitar colisiones de anotaciones."""
    rx = max(xmax - xmin, 1e-6)
    ry = max(ymax - ymin, 1e-6)
    # Normalizar a [0, 1] x [0, 1]
    base = [((px - xmin) / rx, (py - ymin) / ry) for px, py, _ in puntos]
    pos = [[bx, min(0.91, by + 0.11)] for bx, by in base]
    for _ in range(140):
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                dx = pos[i][0] - pos[j][0]
                dy = pos[i][1] - pos[j][1]
                # Separación mínima horizontal y vertical pensada para badges cortos
                min_x, min_y = 0.165, 0.115
                if abs(dx) < min_x and abs(dy) < min_y:
                    sx = 1.0 if dx >= 0 else -1.0
                    sy = 1.0 if dy >= 0 else -1.0
                    push_x = (min_x - abs(dx)) * 0.35 * sx
                    push_y = (min_y - abs(dy)) * 0.35 * sy
                    pos[i][0] += push_x
                    pos[j][0] -= push_x
                    pos[i][1] += push_y
                    pos[j][1] -= push_y
            # Mantener suave atracción al punto original
            pos[i][0] += (base[i][0] - pos[i][0]) * 0.04
            pos[i][1] += (min(0.90, base[i][1] + 0.10) - pos[i][1]) * 0.04
            pos[i][0] = max(0.08, min(0.92, pos[i][0]))
            pos[i][1] = max(0.09, min(0.91, pos[i][1]))
    return [(xmin + px * rx, ymin + py * ry) for px, py in pos]


# ==============================================================================
# GRÁFICAS EDITORIALES 2D (PDF) — SIN SUPERPOSICIÓN, ALTA LEGIBILIDAD
# ==============================================================================
def graficar_benchmark_brier_2x2(comp: dict) -> go.Figure:
    """Matriz 2x2: Brier Crudo vs Brier Calibrado vs Azar Puro (Baloto y Revancha)."""
    paneles = [
        ("Baloto", "balotas", "Baloto — Balotas (01-43)", 1, 1),
        ("Baloto", "superbalota", "Baloto — Superbalota (01-16)", 1, 2),
        ("Revancha", "balotas", "Revancha — Balotas (01-43)", 2, 1),
        ("Revancha", "superbalota", "Revancha — Superbalota (01-16)", 2, 2),
    ]
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[p[2] for p in paneles],
        horizontal_spacing=0.11,
        vertical_spacing=0.22,
    )
    etiquetas_x = ["RF", "MLP", "LogReg", "RF+MLP"]
    claves_m = ["RandomForest", "MLP", "LogReg", "Ensamble_RF_MLP"]

    for juego, grupo, _, r, c in paneles:
        g = comp["juegos"][juego][grupo]
        base = float(g["brier_baseline_azar"])
        raws = [float(g["modelos"][k]["brier_raw"]) for k in claves_m]
        cals = [float(g["modelos"][k]["brier_calibrado"]) for k in claves_m]

        colores_raw = [C_RED if v > base + 0.0005 else "#64748B" for v in raws]
        fig.add_trace(
            go.Bar(
                name="Brier Crudo (rojo = sobreajuste)" if (r == 1 and c == 1) else "Brier Crudo",
                x=etiquetas_x,
                y=raws,
                marker_color=colores_raw,
                text=[f"{v:.4f}" for v in raws],
                textposition="outside",
                textfont=dict(size=7.5, color=C_INK),
                showlegend=(r == 1 and c == 1),
                legendgroup="raw",
            ),
            row=r, col=c,
        )
        fig.add_trace(
            go.Bar(
                name="Brier Calibrado (con alpha*)",
                x=etiquetas_x,
                y=cals,
                marker_color=C_TEAL,
                text=[f"{v:.4f}" for v in cals],
                textposition="outside",
                textfont=dict(size=7.5, color=C_TEAL),
                showlegend=(r == 1 and c == 1),
                legendgroup="cal",
            ),
            row=r, col=c,
        )
        fig.add_hline(
            y=base,
            line_dash="dash",
            line_color=C_NAVY,
            line_width=1.4,
            row=r, col=c,
        )
        y_min = min(min(raws), min(cals), base)
        y_max = max(max(raws), max(cals), base)
        pad_lo = max(0.0003, (y_max - y_min) * 0.25)
        pad_hi = max(0.0005, (y_max - y_min) * 0.55)
        if grupo == "superbalota" and y_max - y_min < 0.0015:
            y_lo, y_hi = base - 0.0010, base + 0.0020
        else:
            y_lo, y_hi = y_min - pad_lo, y_max + pad_hi
        fig.update_yaxes(range=[y_lo, y_hi], tickformat=".4f", gridcolor=C_BORDER_LIGHT, tickfont=dict(size=7.8), row=r, col=c)
        fig.update_xaxes(tickfont=dict(size=8.2, color=C_INK), row=r, col=c)

    fig.add_trace(
        go.Scatter(
            x=[None], y=[None], mode="lines",
            line=dict(color=C_NAVY, dash="dash", width=1.6),
            name="Línea punteada = Azar Puro (menor es mejor)",
        )
    )
    fig.update_annotations(font=dict(size=9.5, color=C_NAVY, family=FONT_FAMILY_PLOT))
    fig.update_layout(
        barmode="group",
        bargap=0.28,
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="center", x=0.5, font=dict(size=8.4)),
    )
    return _aplicar_estilo_plotly(
        fig,
        "Comparativa de Error Brier fuera de muestra (menor barra = mejor calibración)",
        h=340,
        margins=dict(l=54, r=24, t=58, b=66),
    )


def graficar_importancia_rf(comp: dict) -> go.Figure:
    """Importancia Top-8 variables Random Forest (Baloto vs Revancha)."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Baloto — Balotas (Top-8)", "Revancha — Balotas (Top-8)"],
        horizontal_spacing=0.33,
    )
    estaticas = {"f_hist", "b_norm"}
    for col_idx, juego in enumerate(("Baloto", "Revancha"), 1):
        items = comp["juegos"][juego]["balotas"]["rf_top8_variables"][::-1]
        etiquetas = [TRADUCCION_VARS_RF.get(x["variable"], x["variable"]) for x in items]
        valores = [float(x["importancia_pct"]) for x in items]
        colores = [C_AMBER_BAR if x["variable"] in estaticas else C_BLUE for x in items]
        fig.add_trace(
            go.Bar(
                x=valores,
                y=etiquetas,
                orientation="h",
                marker_color=colores,
                text=[f"{v:.1f}%" for v in valores],
                textposition="outside",
                textfont=dict(size=8, color=C_INK),
                showlegend=False,
            ),
            row=1, col=col_idx,
        )
        fig.update_xaxes(range=[0, max(valores) * 1.32], gridcolor=C_BORDER_LIGHT, tickfont=dict(size=7.8), title="Peso %", title_font=dict(size=8), row=1, col=col_idx)
        fig.update_yaxes(tickfont=dict(size=7.8, color=C_BODY), row=1, col=col_idx)

    # Leyenda limpia manual
    fig.add_trace(go.Bar(x=[None], y=[None], marker_color=C_AMBER_BAR, name="Variable estática / acumulada (riesgo memorización)"))
    fig.add_trace(go.Bar(x=[None], y=[None], marker_color=C_BLUE, name="Variable dinámica / rezagada (< t)"))
    fig.update_annotations(font=dict(size=9.5, color=C_NAVY, family=FONT_FAMILY_PLOT))
    fig.update_layout(
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5, font=dict(size=8.2)),
    )
    return _aplicar_estilo_plotly(
        fig,
        "Qué variables pesaron más en Random Forest (Balotas 01-43)",
        h=265,
        margins=dict(l=148, r=28, t=58, b=72),
    )


def graficar_hazard_rate(aud: dict) -> go.Figure:
    """Tasa de riesgo empírica por tramo de atraso (0-3, 4-8, 9-15, 16+) vs probabilidad uniforme."""
    tramos = ["0-3", "4-8", "9-15", "16+"]
    etiquetas = ["0 a 3 s.", "4 a 8 s.", "9 a 15 s.", "16+ s."]
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Balotas 01-43 (Azar: 11.63%)", "Superbalota 01-16 (Azar: 6.25%)"],
        horizontal_spacing=0.12,
    )
    for col_idx, (grupo, base) in enumerate([("balotas", 11.63), ("superbalota", 6.25)], 1):
        v_bal = [float(aud["juegos"]["Baloto"][grupo]["hazard_global_por_gap_pct"][t]) for t in tramos]
        v_rev = [float(aud["juegos"]["Revancha"][grupo]["hazard_global_por_gap_pct"][t]) for t in tramos]
        fig.add_trace(
            go.Bar(
                name="Baloto", x=etiquetas, y=v_bal, marker_color=C_BLUE,
                text=[f"{v:.1f}%" for v in v_bal], textposition="outside",
                textfont=dict(size=7.6, color=C_INK),
                showlegend=(col_idx == 1), legendgroup="bal",
            ),
            row=1, col=col_idx,
        )
        fig.add_trace(
            go.Bar(
                name="Revancha", x=etiquetas, y=v_rev, marker_color=C_TEAL,
                text=[f"{v:.1f}%" for v in v_rev], textposition="outside",
                textfont=dict(size=7.6, color=C_INK),
                showlegend=(col_idx == 1), legendgroup="rev",
            ),
            row=1, col=col_idx,
        )
        fig.add_hline(y=base, line_dash="dash", line_color=C_NAVY, line_width=1.4, row=1, col=col_idx)
        y_max = max(max(v_bal), max(v_rev), base)
        fig.update_yaxes(range=[0, y_max * 1.28], gridcolor=C_BORDER_LIGHT, tickfont=dict(size=8), title="Prob. salida %", title_font=dict(size=8), row=1, col=col_idx)
        fig.update_xaxes(tickfont=dict(size=8.2, color=C_INK), row=1, col=col_idx)

    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=C_NAVY, dash="dash", width=1.5), name="Azar teórico independiente"))
    fig.update_annotations(font=dict(size=9.5, color=C_NAVY, family=FONT_FAMILY_PLOT))
    fig.update_layout(
        barmode="group",
        bargap=0.25,
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5, font=dict(size=8.3)),
    )
    return _aplicar_estilo_plotly(
        fig,
        "Hazard Rate: Probabilidad real de salir según cuántos sorteos lleva atrasada",
        h=245,
        margins=dict(l=52, r=22, t=56, b=66),
    )


def graficar_cuadrante_dinamica(aud: dict, estandar: dict) -> go.Figure:
    """Mapa cuadrante limpio: Pendiente OLS (X) vs Velocidad 1ra derivada (Y) sin superposición."""
    elegidas = estandar["jugada_maestra"]["numeros"]
    max_b = int(estandar["esquema_estandar"]["rango_balota"][1])
    exps_b = aud["juegos"]["Baloto"]["balotas"]["expedientes_por_numero"]
    exps_r = aud["juegos"]["Revancha"]["balotas"]["expedientes_por_numero"]

    xs_all, ys_all, nums_all = [], [], []
    xs_fix, ys_fix, txt_fix = [], [], []
    for b in range(1, max_b + 1):
        eb, er = exps_b[str(b)], exps_r[str(b)]
        xm = round(0.45 * eb["regresion_ols_pendiente_pct"] + 0.55 * er["regresion_ols_pendiente_pct"], 3)
        ym = round(0.45 * eb["derivada_1_velocidad_pct"] + 0.55 * er["derivada_1_velocidad_pct"], 2)
        if b in elegidas:
            idx_p = elegidas.index(b) + 1
            xs_fix.append(xm)
            ys_fix.append(ym)
            txt_fix.append((xm, ym, f"P{idx_p}: #{b:02d}"))
        else:
            xs_all.append(xm)
            ys_all.append(ym)
            nums_all.append(f"{b:02d}")

    all_x = xs_all + xs_fix
    all_y = ys_all + ys_fix
    pad_x = max(0.08, (max(all_x) - min(all_x)) * 0.16)
    pad_y = max(1.0, (max(all_y) - min(all_y)) * 0.22)
    xmin, xmax = min(all_x) - pad_x, max(all_x) + pad_x
    ymin, ymax = min(all_y) - pad_y, max(all_y) + pad_y

    fig = go.Figure()
    # Líneas eje 0
    fig.add_hline(y=0, line_color="#94A3B8", line_width=1.2, line_dash="dash")
    fig.add_vline(x=0, line_color="#94A3B8", line_width=1.2, line_dash="dash")

    # Universo de fondo: número centrado dentro de cada bola (cero colisiones de texto flotante)
    fig.add_trace(
        go.Scatter(
            x=xs_all, y=ys_all,
            mode="markers+text",
            text=nums_all,
            textposition="middle center",
            textfont=dict(size=6.8, color=C_NAVY, family=FONT_FAMILY_PLOT),
            marker=dict(size=17, color="#E2E8F0", line=dict(color="#64748B", width=1.0)),
            name="Resto del universo",
        )
    )
    # 5 Balotas fijadas
    fig.add_trace(
        go.Scatter(
            x=xs_fix, y=ys_fix,
            mode="markers+text",
            text=[f"{b:02d}" for b in elegidas],
            textposition="middle center",
            textfont=dict(size=8.5, color=C_INK, family=FONT_FAMILY_PLOT),
            marker=dict(size=23, color=C_AMBER_BG, line=dict(color=C_AMBER, width=2.4)),
            name="5 Balotas Fijadas (P1-P5)",
        )
    )

    # Anotaciones repelidas solo para las 5 balotas fijadas
    coords_rep = _repeler_etiquetas(txt_fix, xmin, xmax, ymin, ymax)
    for (px, py, lbl), (lx, ly) in zip(txt_fix, coords_rep):
        fig.add_annotation(
            x=px, y=py, ax=lx, ay=ly, axref="x", ayref="y",
            text=f"<b>{lbl}</b>",
            showarrow=True, arrowhead=2, arrowsize=0.8, arrowwidth=1.3, arrowcolor=C_AMBER,
            font=dict(size=8.2, color=C_NAVY, family=FONT_FAMILY_PLOT),
            bgcolor=C_AMBER_BG, bordercolor=C_AMBER, borderwidth=1.0, borderpad=2.5,
        )

    # Títulos discretos en esquinas de cuadrantes
    cuadrantes = [
        (xmax, ymax, "right", "top", "I. Tendencia + Impulso"),
        (xmin, ymax, "left", "top", "II. Rebote Reciente"),
        (xmin, ymin, "left", "bottom", "III. Desaceleración"),
        (xmax, ymin, "right", "bottom", "IV. Freno tras Subida"),
    ]
    for qx, qy, xa, ya, qtxt in cuadrantes:
        fig.add_annotation(
            x=qx, y=qy, text=qtxt, showarrow=False,
            xanchor=xa, yanchor=ya,
            font=dict(size=7.7, color=C_MUTED, family=FONT_FAMILY_PLOT),
            bgcolor="rgba(255,255,255,0.75)", borderpad=2,
        )

    fig.update_xaxes(range=[xmin, xmax], title="Tendencia OLS (pendiente % por ventana deslizante)", gridcolor=C_BORDER_LIGHT, title_font=dict(size=8.8), tickfont=dict(size=8))
    fig.update_yaxes(range=[ymin, ymax], title="Velocidad 1ra derivada (Frec. 15s - Frec. 30s, %)", gridcolor=C_BORDER_LIGHT, title_font=dict(size=8.8), tickfont=dict(size=8))
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.19, xanchor="center", x=0.5, font=dict(size=8.3)))
    return _aplicar_estilo_plotly(
        fig,
        "Mapa Dinámico 2D: Tendencia OLS vs. Velocidad Reciente (promedio ponderado)",
        h=335,
        margins=dict(l=58, r=24, t=50, b=66),
    )


def graficar_wilson_bandas(aud: dict, estandar: dict) -> go.Figure:
    """Intervalos de confianza de Wilson 95% para Baloto y Revancha (01-43)."""
    elegidas = set(estandar["jugada_maestra"]["numeros"])
    max_b = int(estandar["esquema_estandar"]["rango_balota"][1])
    base = 500.0 / max_b
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        subplot_titles=["Baloto — Frecuencia Observada e IC Wilson 95%", "Revancha — Frecuencia Observada e IC Wilson 95%"],
        vertical_spacing=0.16,
    )
    nums = list(range(1, max_b + 1))
    for r_idx, juego in enumerate(("Baloto", "Revancha"), 1):
        exps = aud["juegos"][juego]["balotas"]["expedientes_por_numero"]
        ys, err_up, err_lo, cols, sizes = [], [], [], [], []
        for b in nums:
            e = exps[str(b)]
            p = float(e["frec_pct"])
            lo, hi = float(e["wilson_95_pct"][0]), float(e["wilson_95_pct"][1])
            ys.append(p)
            err_up.append(max(0.0, hi - p))
            err_lo.append(max(0.0, p - lo))
            fuera = (hi < base) or (lo > base)
            if b in elegidas:
                cols.append(C_AMBER_BAR)
                sizes.append(7.5)
            elif fuera:
                cols.append(C_RED)
                sizes.append(6.5)
            else:
                cols.append(C_NAVY_SOFT)
                sizes.append(5.2)

        fig.add_trace(
            go.Scatter(
                x=nums, y=ys, mode="markers",
                marker=dict(color=cols, size=sizes),
                error_y=dict(type="data", symmetric=False, array=err_up, arrayminus=err_lo, color="#94A3B8", thickness=1.1, width=2.2),
                showlegend=False,
            ),
            row=r_idx, col=1,
        )
        fig.add_hline(y=base, line_dash="dash", line_color=C_TEAL, line_width=1.4, row=r_idx, col=1)
        fig.update_yaxes(title="Frec. %", title_font=dict(size=8), gridcolor=C_BORDER_LIGHT, tickfont=dict(size=7.6), row=r_idx, col=1)

    fig.update_xaxes(tickvals=list(range(1, max_b + 1, 2)), tickfont=dict(size=7.6), title="Número de Balota", title_font=dict(size=8.5), row=2, col=1)
    # Leyenda limpia
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color=C_NAVY_SOFT, size=6), name="Dentro de azar normal (IC cruza 11.63%)"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color=C_AMBER_BAR, size=7.5), name="Balotas fijadas (P1-P5)"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color=C_RED, size=6.5), name="Fuera del IC 95% teórico"))
    fig.update_annotations(font=dict(size=9.2, color=C_NAVY, family=FONT_FAMILY_PLOT))
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.19, xanchor="center", x=0.5, font=dict(size=7.9)))
    return _aplicar_estilo_plotly(
        fig,
        "Auditoría de Frecuencia Histórica con Intervalos de Wilson 95%",
        h=320,
        margins=dict(l=52, r=20, t=54, b=66),
    )


def graficar_cdf_posicional(aud: dict, estandar: dict) -> go.Figure:
    """Curvas acumuladas CDF (P1 a P5) con ubicación exacta de las 5 balotas fijadas."""
    elegidas = estandar["jugada_maestra"]["numeros"]
    max_b = int(estandar["esquema_estandar"]["rango_balota"][1])
    exps_b = aud["juegos"]["Baloto"]["balotas"]["expedientes_por_numero"]
    exps_r = aud["juegos"]["Revancha"]["balotas"]["expedientes_por_numero"]
    paleta = [C_NAVY, C_BLUE, C_TEAL, "#7C3AED", C_AMBER]
    nums = list(range(1, max_b + 1))

    fig = go.Figure()
    for band, txt in [(25, "Q1 (25%)"), (50, "Mediana (50%)"), (75, "Q3 (75%)")]:
        fig.add_hline(y=band, line_dash="dot", line_color="#94A3B8", line_width=1.0)
        fig.add_annotation(x=max_b, y=band, text=txt, showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=7.2, color=C_MUTED))

    for idx_k in range(len(elegidas)):
        k = idx_k + 1
        key = f"P{k}"
        ys = [round(0.45 * exps_b[str(b)]["cdf_posicional_pct"][key] + 0.55 * exps_r[str(b)]["cdf_posicional_pct"][key], 2) for b in nums]
        fig.add_trace(
            go.Scatter(
                x=nums, y=ys, mode="lines",
                line=dict(color=paleta[idx_k % len(paleta)], width=2.1),
                name=f"Posición #{k}",
            )
        )
        b_fix = elegidas[idx_k]
        y_fix = ys[b_fix - 1]
        fig.add_trace(
            go.Scatter(
                x=[b_fix], y=[y_fix], mode="markers+text",
                marker=dict(size=10, color=paleta[idx_k % len(paleta)], line=dict(color=C_WHITE, width=1.8)),
                text=[f"#{b_fix:02d} ({y_fix:.0f}%)"],
                textposition="top left" if b_fix > max_b * 0.78 else "top center",
                textfont=dict(size=7.8, color=C_INK),
                showlegend=False,
            )
        )

    fig.update_xaxes(title="Número de Balota (ordenado de menor a mayor)", tickvals=list(range(1, max_b + 1, 3)), gridcolor=C_BORDER_LIGHT, title_font=dict(size=8.6), tickfont=dict(size=7.8))
    fig.update_yaxes(title="Prob. acumulada CDF (%)", range=[0, 105], gridcolor=C_BORDER_LIGHT, title_font=dict(size=8.6), tickfont=dict(size=7.8))
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=8.2)))
    return _aplicar_estilo_plotly(
        fig,
        "Integral Empírica (CDF Posicional): Percentil exacto de cada balota en su posición",
        h=270,
        margins=dict(l=52, r=22, t=50, b=66),
    )


def graficar_superbalota_completa(aud: dict, estandar: dict) -> go.Figure:
    """Comparativa completa de las 16 Superbalotas (Baloto vs Revancha vs Azar 6.25%)."""
    sb_e = estandar["expediente_superbalota"]
    fij = int(sb_e["numero_fijado"])
    op2 = int(sb_e["opcion_2"])
    op3 = int(sb_e["opcion_3"])
    max_sb = int(estandar["esquema_estandar"]["rango_sb"][1])
    base = 100.0 / max_sb

    nums = list(range(1, max_sb + 1))
    etq = [f"{b:02d}" for b in nums]
    y_b = [float(aud["juegos"]["Baloto"]["superbalota"]["expedientes_por_numero"][str(b)]["frec_pct"]) for b in nums]
    y_r = [float(aud["juegos"]["Revancha"]["superbalota"]["expedientes_por_numero"][str(b)]["frec_pct"]) for b in nums]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Baloto (%)", x=etq, y=y_b, marker_color=C_BLUE))
    fig.add_trace(go.Bar(name="Revancha (%)", x=etq, y=y_r, marker_color=C_TEAL))
    fig.add_hline(y=base, line_dash="dash", line_color=C_RED, line_width=1.4)

    y_max = max(max(y_b), max(y_r), base)
    for num_m, lbl, col_m in [(fij, "FIJADA", C_AMBER), (op2, "Op.2", C_NAVY_SOFT), (op3, "Op.3", C_MUTED)]:
        ym = max(y_b[num_m - 1], y_r[num_m - 1])
        fig.add_annotation(
            x=num_m - 1, y=ym + y_max * 0.04,
            text=f"<b>{lbl}</b>", showarrow=False,
            font=dict(size=7.4, color=col_m),
            bgcolor=C_AMBER_BG if lbl == "FIJADA" else C_CARD,
            bordercolor=col_m, borderwidth=0.8, borderpad=1.5,
        )

    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=C_RED, dash="dash", width=1.4), name=f"Azar teórico ({base:.2f}%)"))
    fig.update_xaxes(title="Número de Superbalota", tickfont=dict(size=8.2, color=C_INK), title_font=dict(size=8.5))
    fig.update_yaxes(title="Frecuencia histórica (%)", range=[0, y_max * 1.25], gridcolor=C_BORDER_LIGHT, tickfont=dict(size=8), title_font=dict(size=8.5))
    fig.update_layout(barmode="group", bargap=0.22, legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=8.2)))
    return _aplicar_estilo_plotly(
        fig,
        f"Auditoría Completa Superbalota (01-{max_sb:02d}): Frecuencia Observada vs. Azar Puro",
        h=260,
        margins=dict(l=52, r=22, t=50, b=66),
    )


def graficar_micro_posicion(exp: dict) -> go.Figure:
    """Barras horizontales limpias Top-5 candidatos para una posición específica."""
    cands = exp["top5_candidatos_posicion"][::-1]
    fij = int(exp["numero_fijado"])
    etq = [f"#{c['numero']:02d} ({c['prob_ocupar_posicion_pct']:.1f}%)" for c in cands]
    vals = [float(c["score_posicional"]) for c in cands]
    cols = [C_AMBER_BAR if int(c["numero"]) == fij else "#64748B" for c in cands]

    fig = go.Figure(
        data=[
            go.Bar(
                x=vals, y=etq, orientation="h",
                marker_color=cols,
                text=[f"{v:.1f} pts" for v in vals],
                textposition="outside",
                textfont=dict(size=8.6, color=C_INK),
            )
        ]
    )
    fig.update_xaxes(range=[0, max(vals) * 1.38], gridcolor=C_BORDER_LIGHT, tickfont=dict(size=8), title="Score Posicional", title_font=dict(size=8.2))
    fig.update_yaxes(tickfont=dict(size=8.6, color=C_INK))
    return _aplicar_estilo_plotly(
        fig,
        f"Top-5 Candidatos Posición #{exp['posicion_num']}",
        h=228,
        margins=dict(l=90, r=28, t=38, b=36),
    )


# ==============================================================================
# GRÁFICA 3D INTERACTIVA EXCLUSIVA PARA PORTAL WEB (HTML)
# ==============================================================================
def construir_figura_3d_web(estandar: dict) -> go.Figure:
    """Espacio 3D interactivo WebGL en paleta ejecutiva clara (solo navegador)."""
    univ = estandar["universo_3d"]
    elegidas = estandar["jugada_maestra"]["numeros"]
    set_elegidas = set(elegidas)
    exps = estandar["expedientes_6_posiciones"]

    otros = [u for u in univ if u["balota"] not in set_elegidas]
    fijadas = [u for u in univ if u["balota"] in set_elegidas]

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=[u["x_rezago"] for u in otros],
        y=[u["y_racha30"] for u in otros],
        z=[u["z_prob_mlp"] for u in otros],
        mode="markers+text",
        text=[u["etiqueta"] for u in otros],
        textposition="top center",
        textfont=dict(size=8.5, color="#64748B"),
        marker=dict(size=4.8, color="#94A3B8", opacity=0.55),
        name="Universo Restante",
    ))
    fig.add_trace(go.Scatter3d(
        x=[u["x_rezago"] for u in fijadas],
        y=[u["y_racha30"] for u in fijadas],
        z=[u["z_prob_mlp"] for u in fijadas],
        mode="markers+text",
        text=[f"P{elegidas.index(u['balota'])+1}: #{u['balota']:02d}" for u in fijadas],
        textposition="top center",
        textfont=dict(size=11, color=C_NAVY),
        marker=dict(size=10, color=C_AMBER_BAR, line=dict(color=C_NAVY, width=1.8)),
        name="5 Balotas Fijadas (P1-P5)",
    ))
    for exp in exps:
        cands_nums = {c["numero"] for c in exp["top5_candidatos_posicion"]}
        fij_num = exp["numero_fijado"]
        pts_pos = [u for u in univ if u["balota"] in cands_nums]
        fig.add_trace(go.Scatter3d(
            x=[u["x_rezago"] for u in pts_pos],
            y=[u["y_racha30"] for u in pts_pos],
            z=[u["z_prob_mlp"] for u in pts_pos],
            mode="markers+text",
            text=[f"FIJADA #{u['balota']:02d}" if u["balota"] == fij_num else f"Alt #{u['balota']:02d}" for u in pts_pos],
            textposition="top center",
            textfont=dict(size=10.5, color=C_NAVY),
            marker=dict(
                size=[12 if u["balota"] == fij_num else 7.5 for u in pts_pos],
                color=[C_AMBER_BAR if u["balota"] == fij_num else C_TEAL for u in pts_pos],
            ),
            name=f"Posición #{exp['posicion_num']} (#{fij_num:02d})",
            visible=False,
        ))

    botones = [
        dict(label="Vista Global 3D", method="update", args=[{"visible": [True, True] + [False] * len(exps)}]),
    ]
    for idx, exp in enumerate(exps):
        vis = [False] * (2 + len(exps))
        vis[2 + idx] = True
        botones.append(dict(label=f"P{exp['posicion_num']}: #{exp['numero_fijado']:02d}", method="update", args=[{"visible": vis}]))

    fig.update_layout(
        title=dict(text="Espacio 3D Interactivo: Rezago (X) x Racha 30s (Y) x Prob. MLP % (Z)", font=dict(family=FONT_FAMILY_PLOT, size=13, color=C_NAVY)),
        updatemenus=[dict(
            type="buttons", direction="right", x=0.0, y=1.13,
            bgcolor=C_CARD, bordercolor=C_BORDER, font=dict(color=C_NAVY, size=10.5),
            buttons=botones,
        )],
        scene=dict(
            xaxis=dict(title="X: Rezago (s.)", backgroundcolor=C_CARD, gridcolor=C_BORDER),
            yaxis=dict(title="Y: Racha 30s", backgroundcolor=C_CARD, gridcolor=C_BORDER),
            zaxis=dict(title="Z: Prob. MLP (%)", backgroundcolor=C_CARD, gridcolor=C_BORDER),
        ),
        paper_bgcolor=C_WHITE,
        font=dict(color=C_BODY, family=FONT_FAMILY_PLOT),
        height=460,
        margin=dict(l=10, r=10, t=82, b=10),
    )
    fig.update_xaxes(type="category")
    return fig


# ==============================================================================
# PORTAL HTML Y RESUMEN TXT (COMPATIBLES CON portfolio_ds.py)
# ==============================================================================
def generar_ficha_html(reporte: dict) -> str:
    estandar = ejecutar_motor_estandar(reporte)
    aud = _cargar_auditoria_profunda()
    comp = _cargar_comparativa_rf_mlp()
    jm = estandar["jugada_maestra"]
    esq = estandar["esquema_estandar"]
    sorteo_obj = int(reporte["ultimo_sorteo_base"]) + 1
    dia_obj = html_esc(str(reporte["proximo_dia_objetivo"]))
    nums_u = " - ".join(f"{n:02d}" for n in jm["numeros"])
    fig_3d_html = construir_figura_3d_web(estandar).to_html(full_html=False, include_plotlyjs=False)

    banner_bench = ""
    if comp:
        gb = comp["juegos"]["Baloto"]["balotas"]["ganador_brier_oos"]
        gr = comp["juegos"]["Revancha"]["balotas"]["ganador_brier_oos"]
        banner_bench = (
            f"<div style='background:{C_BLUE_BG};border:1px solid #BFDBFE;border-radius:8px;padding:10px 14px;margin:10px 0;font-size:0.84rem;color:{C_INK};'>"
            f"<strong>Benchmark estricto RF vs. MLP (lags &lt; t):</strong> "
            f"Mejor Brier Baloto = <strong>{html_esc(gb)}</strong> | Revancha = <strong>{html_esc(gr)}</strong> "
            f"(Baseline azar puro: <code>0.10276</code> Balotas / <code>0.05859</code> SB). "
            f"El informe PDF explica línea por línea cada indicador y sus intervalos de confianza."
            f"</div>"
        )

    tarjetas = []
    for exp in estandar["expedientes_6_posiciones"]:
        num = int(exp["numero_fijado"])
        linea_aud = ""
        if aud:
            eb = aud["juegos"]["Baloto"]["balotas"]["expedientes_por_numero"].get(str(num), {})
            er = aud["juegos"]["Revancha"]["balotas"]["expedientes_por_numero"].get(str(num), {})
            if eb and er:
                linea_aud = (
                    f"<br/>• <strong>Wilson 95%:</strong> Bal {eb['wilson_95_pct']} / Rev {er['wilson_95_pct']}"
                    f" | <strong>Z-score:</strong> Bal {eb['z_score_uniforme']:+.2f} / Rev {er['z_score_uniforme']:+.2f}"
                    f"<br/>• <strong>Velocidad (1ra deriv.):</strong> Bal {eb['derivada_1_velocidad_pct']:+.2f}% / Rev {er['derivada_1_velocidad_pct']:+.2f}%"
                )
        tarjetas.append(
            f"<div style='background:{C_CARD};border:1px solid {C_BORDER};border-top:3px solid {C_AMBER_BAR};border-radius:8px;padding:12px;'>"
            f"<div style='color:{C_NAVY};font-weight:700;font-size:0.92rem;'>{html_esc(exp['titulo'])} · Cuartil {html_esc(exp['rango_cuartil_p25_p75'])}</div>"
            f"<div style='margin:4px 0;font-size:1.05rem;color:{C_AMBER};font-weight:700;'>Fijada: #{num:02d} ({exp['score_posicional']} pts)</div>"
            f"<div style='font-size:0.81rem;color:{C_BODY};line-height:1.45;'>"
            f"• <strong>Reservas:</strong> Op.2 <strong>#{exp['opcion_2']:02d}</strong> | Op.3 <strong>#{exp['opcion_3']:02d}</strong><br/>"
            f"• <strong>Prob. en puesto #{exp['posicion_num']}:</strong> {exp['prob_ocupar_posicion_pct']}% | Mediana: #{exp['mediana_historica']:02d}<br/>"
            f"• <strong>MLP Calibrada:</strong> Bal {exp['prob_mlp_bal']}% / Rev {exp['prob_mlp_rev']}% | Gap: {exp['gap_prom']}s | Racha 30s: {exp['racha_30']}"
            f"{linea_aud}<br/>"
            f"• <strong>Criterio:</strong> {html_esc(exp['justificacion'])}"
            f"</div></div>"
        )

    sb_e = estandar["expediente_superbalota"]
    tarjetas.append(
        f"<div style='background:{C_TEAL_BG};border:1px solid #99F6E4;border-top:3px solid {C_TEAL};border-radius:8px;padding:12px;'>"
        f"<div style='color:{C_TEAL};font-weight:700;font-size:0.92rem;'>{html_esc(sb_e['titulo'])}</div>"
        f"<div style='margin:4px 0;font-size:1.05rem;color:{C_NAVY};font-weight:700;'>Fijada: #{sb_e['numero_fijado']:02d} ({sb_e['score_posicional']} pts)</div>"
        f"<div style='font-size:0.81rem;color:{C_BODY};line-height:1.45;'>"
        f"• <strong>Reservas SB:</strong> Op.2 <strong>#{sb_e['opcion_2']:02d}</strong> | Op.3 <strong>#{sb_e['opcion_3']:02d}</strong><br/>"
        f"• <strong>MLP Calibrada SB:</strong> Bal {sb_e['prob_mlp_bal']}% / Rev {sb_e['prob_mlp_rev']}%<br/>"
        f"• <strong>Criterio:</strong> {html_esc(sb_e['justificacion'])}"
        f"</div></div>"
    )

    grid = f"<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(275px,1fr));gap:12px;margin-top:10px;'>{''.join(tarjetas)}</div>"
    return (
        f"<div style='background:{C_WHITE};border:1px solid {C_BORDER};border-radius:12px;padding:18px;margin-top:14px;color:{C_INK};font-family:{FONT_FAMILY_PLOT};'>"
        f"<div style='background:{C_NAVY};color:{C_WHITE};border-radius:8px;padding:12px 16px;'>"
        f"<div style='font-size:1.02rem;font-weight:700;'>ML.MILLONARIO — EXPEDIENTE TÉCNICO SORTEO #{sorteo_obj} ({dia_obj.upper()})</div>"
        f"<div style='font-size:0.82rem;color:#CBD5E1;margin-top:3px;'>{html_esc(esq['nombre_estandar'])} · Muestra: {esq['muestra_auditada']} sorteos · Campana [P16-P84]: {esq['campana_suma']}</div>"
        f"</div>"
        f"<div style='margin:12px 0;padding:10px 14px;background:{C_AMBER_BG};border:1px solid #FCD34D;border-radius:8px;font-size:0.95rem;color:{C_INK};'>"
        f"<strong>Jugada Maestra Fijada:</strong> <code>{nums_u}</code> | <strong>SB {jm['sb']:02d}</strong> "
        f"&nbsp;(Suma: <strong>{jm['suma']}</strong> · Paridad: <strong>{jm['paridad']}</strong> · &gt;{esq['umbral_anti_fechas']}: <strong>{jm['altos']}</strong>)"
        f"</div>"
        f"{banner_bench}{grid}"
        f"<div style='margin-top:14px;border:1px solid {C_BORDER_LIGHT};border-radius:8px;padding:6px;'>{fig_3d_html}</div>"
        f"</div>"
    )


def generar_ficha_texto(reporte: dict) -> str:
    estandar = ejecutar_motor_estandar(reporte)
    jm = estandar["jugada_maestra"]
    comp = _cargar_comparativa_rf_mlp()
    sorteo_base = int(reporte["ultimo_sorteo_base"])
    sorteo_obj = sorteo_base + 1
    dia_obj = reporte["proximo_dia_objetivo"]
    nums_u = " - ".join(f"{n:02d}" for n in jm["numeros"])
    out = [
        "==========================================================================",
        f" INFORME TECNICO EJECUTIVO — SORTEO #{sorteo_obj} ({dia_obj.upper()})",
        f" Base auditada: Sorteo #{sorteo_base} ({reporte['fecha_ultimo_sorteo']})",
        "==========================================================================",
        f"JUGADA MAESTRA FIJADA: {nums_u} | SB {jm['sb']:02d} (Suma {jm['suma']}, {jm['paridad']})",
    ]
    for exp in estandar["expedientes_6_posiciones"]:
        out.append(
            f"  - {exp['titulo']} {exp['rango_cuartil_p25_p75']} -> Fijada #{exp['numero_fijado']:02d} "
            f"({exp['score_posicional']} pts, Prob Pos: {exp['prob_ocupar_posicion_pct']}%) | "
            f"Op.2: #{exp['opcion_2']:02d} | Op.3: #{exp['opcion_3']:02d}"
        )
    sb_e = estandar["expediente_superbalota"]
    out.append(
        f"  - {sb_e['titulo']} -> Fijada #{sb_e['numero_fijado']:02d} ({sb_e['score_posicional']} pts) | "
        f"Op.2: #{sb_e['opcion_2']:02d} | Op.3: #{sb_e['opcion_3']:02d}"
    )
    if comp:
        out.append("--------------------------------------------------------------------------")
        out.append("BENCHMARK ESTRICTO (LAGS < t) — GANADOR BRIER FUERA DE MUESTRA:")
        for j in ("Baloto", "Revancha"):
            for g in ("balotas", "superbalota"):
                grp = comp["juegos"][j][g]
                out.append(f"  - {j} {g}: Ganador={grp['ganador_brier_oos']} | Brier Azar={grp['brier_baseline_azar']:.5f}")
    return "\n".join(out)


# ==============================================================================
# INFORME EJECUTIVO PDF (10 PÁGINAS EDITORIALES — TEMA CLARO)
# ==============================================================================
def _pintar_lienzo_editorial(canvas, doc) -> None:
    canvas.saveState()
    ancho, alto = letter
    # Fondo blanco limpio
    canvas.setFillColor(colors.HexColor(C_WHITE))
    canvas.rect(0, 0, ancho, alto, stroke=0, fill=1)

    if doc.page > 1:
        # Encabezado sutil desde página 2
        canvas.setFillColor(colors.HexColor(C_NAVY))
        canvas.rect(0, alto - 0.10 * inch, ancho, 0.10 * inch, stroke=0, fill=1)
        canvas.setStrokeColor(colors.HexColor(C_BORDER_LIGHT))
        canvas.setLineWidth(0.7)
        canvas.line(0.55 * inch, alto - 0.36 * inch, ancho - 0.55 * inch, alto - 0.36 * inch)
        canvas.setFont(FONT_BOLD, 7.2)
        canvas.setFillColor(colors.HexColor(C_NAVY))
        canvas.drawString(0.55 * inch, alto - 0.30 * inch, "ML.MILLONARIO  |  BOLETÍN TÉCNICO Y AUDITORÍA ESTADÍSTICA")
        canvas.setFont(FONT_REG, 7.2)
        canvas.setFillColor(colors.HexColor(C_MUTED))
        canvas.drawRightString(ancho - 0.55 * inch, alto - 0.30 * inch, "Estándar Multi-Lotería Verificado")

    # Pie de página elegante en todas las páginas
    canvas.setStrokeColor(colors.HexColor(C_BORDER_LIGHT))
    canvas.setLineWidth(0.7)
    canvas.line(0.55 * inch, 0.44 * inch, ancho - 0.55 * inch, 0.44 * inch)
    canvas.setFont(FONT_REG, 7.2)
    canvas.setFillColor(colors.HexColor(C_MUTED))
    canvas.drawString(0.55 * inch, 0.28 * inch, "Análisis probabilístico basado en datos históricos auditados. No garantiza resultados futuros.")
    canvas.setFont(FONT_BOLD, 7.4)
    canvas.setFillColor(colors.HexColor(C_NAVY))
    canvas.drawRightString(ancho - 0.55 * inch, 0.28 * inch, f"Página {doc.page}")
    canvas.restoreState()


def _construir_estilos() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()["Normal"]
    return {
        "kicker": ParagraphStyle("Kicker", parent=base, fontName=FONT_BOLD, fontSize=8.0, textColor=colors.HexColor("#93C5FD"), leading=10, spaceAfter=4),
        "cover_title": ParagraphStyle("CoverT", parent=base, fontName=FONT_BOLD, fontSize=21.0, textColor=colors.HexColor(C_WHITE), leading=25.0, spaceAfter=6),
        "cover_sub": ParagraphStyle("CoverS", parent=base, fontName=FONT_REG, fontSize=9.6, textColor=colors.HexColor("#E2E8F0"), leading=13.5),
        "h1": ParagraphStyle("H1", parent=base, fontName=FONT_BOLD, fontSize=12.6, textColor=colors.HexColor(C_NAVY), leading=16, spaceBefore=2, spaceAfter=4),
        "h2": ParagraphStyle("H2", parent=base, fontName=FONT_BOLD, fontSize=9.6, textColor=colors.HexColor(C_NAVY_SOFT), leading=13, spaceBefore=6, spaceAfter=3),
        "body": ParagraphStyle("Body", parent=base, fontName=FONT_REG, fontSize=8.3, textColor=colors.HexColor(C_BODY), leading=11.6, spaceAfter=4),
        "small": ParagraphStyle("Small", parent=base, fontName=FONT_REG, fontSize=7.4, textColor=colors.HexColor(C_BODY), leading=10.2),
        "small_b": ParagraphStyle("SmallB", parent=base, fontName=FONT_BOLD, fontSize=7.4, textColor=colors.HexColor(C_INK), leading=10.2),
        "tbl_hdr": ParagraphStyle("TblH", parent=base, fontName=FONT_BOLD, fontSize=7.4, textColor=colors.HexColor(C_WHITE), leading=9.5, alignment=TA_LEFT),
        "tbl_hdr_c": ParagraphStyle("TblHC", parent=base, fontName=FONT_BOLD, fontSize=7.4, textColor=colors.HexColor(C_WHITE), leading=9.5, alignment=TA_CENTER),
        "tbl_cell": ParagraphStyle("TblC", parent=base, fontName=FONT_REG, fontSize=7.3, textColor=colors.HexColor(C_BODY), leading=9.6),
        "tbl_cell_c": ParagraphStyle("TblCC", parent=base, fontName=FONT_REG, fontSize=7.3, textColor=colors.HexColor(C_BODY), leading=9.6, alignment=TA_CENTER),
        "kpi_lbl": ParagraphStyle("KpiL", parent=base, fontName=FONT_BOLD, fontSize=7.0, textColor=colors.HexColor(C_MUTED), leading=9, alignment=TA_CENTER),
        "kpi_val": ParagraphStyle("KpiV", parent=base, fontName=FONT_BOLD, fontSize=13.5, textColor=colors.HexColor(C_NAVY), leading=16, alignment=TA_CENTER),
        "kpi_sub": ParagraphStyle("KpiS", parent=base, fontName=FONT_REG, fontSize=6.9, textColor=colors.HexColor(C_MUTED), leading=9, alignment=TA_CENTER),
        "ball_num": ParagraphStyle("BallN", parent=base, fontName=FONT_BOLD, fontSize=13.0, textColor=colors.HexColor(C_INK), leading=15, alignment=TA_CENTER),
        "ball_lbl": ParagraphStyle("BallL", parent=base, fontName=FONT_BOLD, fontSize=6.6, textColor=colors.HexColor(C_MUTED), leading=8, alignment=TA_CENTER),
        "callout": ParagraphStyle("Callout", parent=base, fontName=FONT_REG, fontSize=7.9, textColor=colors.HexColor(C_BODY), leading=11.0),
    }


def _bloque_titulo_seccion(st: dict, numero: str, titulo: str, subtitulo: str) -> Table:
    tbl = Table(
        [[Paragraph(f"<font color='{C_BLUE}'><b>SECCIÓN {numero}</b></font>  |  {_esc(titulo)}", st["h1"])],
         [Paragraph(_esc(subtitulo), st["small"])]],
        colWidths=[7.4 * inch],
    )
    tbl.setStyle(TableStyle([
        ("LINEBEFORE", (0, 0), (0, -1), 3.2, colors.HexColor(C_NAVY)),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(C_CARD)),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (0, 0), 5),
        ("BOTTOMPADDING", (0, 0), (0, 0), 1),
        ("TOPPADDING", (0, 1), (0, 1), 0),
        ("BOTTOMPADDING", (0, 1), (0, 1), 5),
    ]))
    return tbl


def _caja_explicacion(st: dict, titulo: str, html_cuerpo: str, color_borde: str = C_BLUE, color_bg: str = C_BLUE_BG) -> Table:
    tbl = Table(
        [[Paragraph(f"<font color='{color_borde}'><b>{_esc(titulo)}</b></font><br/>{html_cuerpo}", st["callout"])]],
        colWidths=[7.4 * inch],
    )
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(color_bg)),
        ("LINEBEFORE", (0, 0), (0, -1), 2.8, colors.HexColor(color_borde)),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(C_BORDER_LIGHT)),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return tbl


def _explicar_seleccion_posicion(exp: dict, estandar: dict) -> str:
    """Explica claramente por qué la balota elegida ganó o por qué se descartó al líder individual."""
    cands = exp["top5_candidatos_posicion"]
    lider = cands[0]
    fij = int(exp["numero_fijado"])
    k = int(exp["posicion_num"])
    esq = estandar["esquema_estandar"]
    jm = estandar["jugada_maestra"]

    if int(lider["numero"]) == fij:
        return (
            f"<b>Decisión:</b> La balota <b>#{fij:02d}</b> lidera de forma directa el ranking posicional "
            f"({exp['score_posicional']} pts) y encaja en la combinación creciente sin romper la campana de suma "
            f"{_esc(esq['campana_suma'])} ni la paridad ({_esc(jm['paridad'])})."
        )
    otras = [x for x in jm["numeros"] if x != fij]
    motivo = (
        f"ya fue asignada en otra posición de la misma jugada"
        if int(lider["numero"]) in otras
        else f"rompía alguna restricción global (orden estricto creciente b1 &lt; b2 &lt; b3 &lt; b4 &lt; b5, "
             f"suma dentro de {_esc(esq['campana_suma'])}, paridad equilibrada 2P/3I o 3P/2I, o mínimo 2 balotas &gt;{esq['umbral_anti_fechas']})"
    )
    return (
        f"<b>Por qué no ganó #{int(lider['numero']):02d} ({lider['score_posicional']} pts):</b> Aunque lideró el puntaje individual "
        f"del puesto #{k}, {motivo}. Por optimización conjunta se fijó <b>#{fij:02d}</b> ({exp['score_posicional']} pts, "
        f"prob. posicional {exp['prob_ocupar_posicion_pct']}%)."
    )


def _construir_tarjeta_posicion(st: dict, exp: dict, aud: dict | None, estandar: dict, ruta_png: Path) -> KeepTogether:
    k = int(exp["posicion_num"])
    num = int(exp["numero_fijado"])

    cab = Table(
        [[
            Paragraph(f"<font color='{C_WHITE}'><b>POSICIÓN #{k} (ORDENADA)  —  BALOTA FIJADA: #{num:02d}</b></font>", ParagraphStyle("PH", fontName=FONT_BOLD, fontSize=9.4, textColor=colors.HexColor(C_WHITE))),
            Paragraph(f"<font color='#FEF3C7'><b>Cuartil P25-P75: {_esc(exp['rango_cuartil_p25_p75'])}  |  Mediana: #{exp['mediana_historica']:02d}</b></font>", ParagraphStyle("PHR", fontName=FONT_BOLD, fontSize=7.8, textColor=colors.HexColor("#FEF3C7"), alignment=TA_RIGHT)),
        ]],
        colWidths=[4.2 * inch, 3.2 * inch],
    )
    cab.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(C_NAVY)),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))

    filas = [
        [Paragraph("Parámetro", st["tbl_hdr"]), Paragraph("Valor medido (Baloto / Revancha)", st["tbl_hdr"])],
        [Paragraph("Titular / Reservas", st["small_b"]), Paragraph(f"<b>#{num:02d}</b> ({exp['score_posicional']} pts)  |  Op.2: <b>#{exp['opcion_2']:02d}</b>  |  Op.3: <b>#{exp['opcion_3']:02d}</b>", st["tbl_cell"])],
        [Paragraph("Exactitud en puesto #" + str(k), st["small_b"]), Paragraph(f"<b>{exp['prob_ocupar_posicion_pct']}%</b> de las veces ocupa exactamente el puesto #{k}.", st["tbl_cell"])],
        [Paragraph("MLP Calibrada", st["small_b"]), Paragraph(f"Baloto: {exp['prob_mlp_bal']}%  |  Revancha: {exp['prob_mlp_rev']}% <i>(contraída con alpha* hacia 11.63%; ver Secc. 2)</i>", st["tbl_cell"])],
        [Paragraph("Dinámica reciente", st["small_b"]), Paragraph(f"Rezago promedio: <b>{exp['gap_prom']} s.</b>  |  Racha últimos 30s (ambos): <b>{exp['racha_30']}</b>", st["tbl_cell"])],
    ]

    lectura_wilson = ""
    if aud:
        eb = aud["juegos"]["Baloto"]["balotas"]["expedientes_por_numero"][str(num)]
        er = aud["juegos"]["Revancha"]["balotas"]["expedientes_por_numero"][str(num)]
        cdf_b = eb["cdf_posicional_pct"][f"P{k}"]
        cdf_r = er["cdf_posicional_pct"][f"P{k}"]
        filas.extend([
            [Paragraph("Frec. e IC Wilson 95%", st["small_b"]), Paragraph(f"Bal: {eb['frec_pct']}% [{eb['wilson_95_pct'][0]}-{eb['wilson_95_pct'][1]}]% (Z={eb['z_score_uniforme']:+.2f})<br/>Rev: {er['frec_pct']}% [{er['wilson_95_pct'][0]}-{er['wilson_95_pct'][1]}]% (Z={er['z_score_uniforme']:+.2f})", st["tbl_cell"])],
            [Paragraph("Derivadas 1ra y 2da", st["small_b"]), Paragraph(f"Vel (15s-30s): Bal {eb['derivada_1_velocidad_pct']:+.2f}% / Rev {er['derivada_1_velocidad_pct']:+.2f}%<br/>Acel: Bal {eb['derivada_2_aceleracion_pct']:+.2f}% / Rev {er['derivada_2_aceleracion_pct']:+.2f}%", st["tbl_cell"])],
            [Paragraph("Regresión OLS / Int.", st["small_b"]), Paragraph(f"Pend. OLS: Bal {eb['regresion_ols_pendiente_pct']:+.3f}% (R2={eb['regresion_ols_r2']}) / Rev {er['regresion_ols_pendiente_pct']:+.3f}% (R2={er['regresion_ols_r2']})<br/>Int. exceso 100s: Bal {eb['integral_exceso_100s']:+.2f} / Rev {er['integral_exceso_100s']:+.2f}", st["tbl_cell"])],
            [Paragraph("LogReg Cal. / CDF / Haz.", st["small_b"]), Paragraph(f"LogReg cal.: Bal {eb['prob_logreg_calibrada_pct']}% / Rev {er['prob_logreg_calibrada_pct']}%<br/>CDF en P#{k}: Bal {cdf_b}% / Rev {cdf_r}%  |  Hazard tramo: {eb['hazard_tramo_pct']}% / {er['hazard_tramo_pct']}%", st["tbl_cell"])],
        ])
        base_b = float(aud["juegos"]["Baloto"]["balotas"]["prob_uniforme_pct"])
        b_ok = eb["wilson_95_pct"][0] <= base_b <= eb["wilson_95_pct"][1]
        r_ok = er["wilson_95_pct"][0] <= base_b <= er["wilson_95_pct"][1]
        if b_ok and r_ok:
            lectura_wilson = f"<b>Lectura Wilson 95%:</b> En ambos juegos su intervalo contiene {base_b:.2f}%, lo que confirma frecuencia compatible con azar uniforme normal."
        else:
            lectura_wilson = f"<b>Lectura Wilson 95%:</b> Al menos uno de sus intervalos no cruza {base_b:.2f}% (desviación histórica a monitorear; verificar frente a test global Chi-cuadrado)."

    t_izq = Table(filas, colWidths=[1.38 * inch, 2.74 * inch])
    t_izq.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(C_NAVY_SOFT)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(C_WHITE), colors.HexColor(C_ZEBRA)]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(C_BORDER)),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))

    img_k = Image(str(ruta_png), width=3.14 * inch, height=1.86 * inch)
    cuerpo = Table([[t_izq, img_k]], colWidths=[4.18 * inch, 3.22 * inch])
    cuerpo.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(C_WHITE)),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(C_BORDER)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))

    exp_txt = (
        f"{_explicar_seleccion_posicion(exp, estandar)}<br/>"
        f"<b>Vector de origen:</b> {_esc(exp['justificacion'])}. {lectura_wilson}"
    )
    pie = Table([[Paragraph(exp_txt, st["small"])]], colWidths=[7.4 * inch])
    pie.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(C_AMBER_BG)),
        ("LINEBEFORE", (0, 0), (0, -1), 2.8, colors.HexColor(C_AMBER)),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#FCD34D")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]))

    return KeepTogether([cab, cuerpo, pie, Spacer(1, 10)])


def generar_informe_ejecutivo_pdf(
    reporte: dict,
    df_seg: pd.DataFrame | None,
    ruta_pdf: Path,
    figs: dict | None = None,
) -> Path:
    """Genera el Boletín Técnico Editorial de 10 páginas en tema claro con verificación exhaustiva."""
    ruta_pdf.parent.mkdir(parents=True, exist_ok=True)
    estandar = ejecutar_motor_estandar(reporte)
    aud = _cargar_auditoria_profunda()
    comp = _cargar_comparativa_rf_mlp()
    jm = estandar["jugada_maestra"]
    esq = estandar["esquema_estandar"]

    sorteo_base = int(reporte["ultimo_sorteo_base"])
    sorteo_obj = sorteo_base + 1
    dia_obj = str(reporte["proximo_dia_objetivo"])
    fecha_base = str(reporte["fecha_ultimo_sorteo"])
    nums_u = " - ".join(f"{n:02d}" for n in jm["numeros"])

    # Exportar gráficas limpias en alta resolución
    carpeta_imgs = ruta_pdf.parent / "_tmp_pdf_charts"
    carpeta_imgs.mkdir(parents=True, exist_ok=True)
    imgs_limpiar: list[Path] = []

    def _exportar_png(fig: go.Figure, nombre: str, w: int, h: int) -> Path:
        out = carpeta_imgs / f"{nombre}.png"
        fig.write_image(str(out), width=w, height=h, scale=2)
        imgs_limpiar.append(out)
        return out

    ruta_brier = _exportar_png(graficar_benchmark_brier_2x2(comp), "brier_2x2", 740, 340) if comp else None
    ruta_rf_imp = _exportar_png(graficar_importancia_rf(comp), "rf_imp", 740, 265) if comp else None
    ruta_haz = _exportar_png(graficar_hazard_rate(aud), "hazard", 740, 245) if aud else None
    ruta_cuad = _exportar_png(graficar_cuadrante_dinamica(aud, estandar), "cuadrante", 740, 335) if aud else None
    ruta_wilson = _exportar_png(graficar_wilson_bandas(aud, estandar), "wilson", 740, 320) if aud else None
    ruta_cdf = _exportar_png(graficar_cdf_posicional(aud, estandar), "cdf_pos", 740, 270) if aud else None
    ruta_sb = _exportar_png(graficar_superbalota_completa(aud, estandar), "sb_16", 740, 260) if aud else None

    rutas_pos: dict[int, Path] = {}
    for exp in estandar["expedientes_6_posiciones"]:
        k = int(exp["posicion_num"])
        rutas_pos[k] = _exportar_png(graficar_micro_posicion(exp), f"pos_{k}", 384, 228)

    # Configurar documento
    doc = SimpleDocTemplate(
        str(ruta_pdf),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.52 * inch,
        bottomMargin=0.58 * inch,
    )
    st = _construir_estilos()
    story = []

    # ------------------------------------------------------------------
    # PÁGINA 1: PORTADA EJECUTIVA + KPIs + DICTAMEN + MAPA DE LECTURA
    # ------------------------------------------------------------------
    portada = Table(
        [
            [Paragraph("ML.MILLONARIO  |  SISTEMA ESTÁNDAR DE AUDITORÍA MULTI-LOTERÍA", st["kicker"])],
            [Paragraph(f"Informe Técnico Ejecutivo y Verificación Estadística<br/>Sorteo Objetivo #{sorteo_obj} ({_esc(dia_obj)})", st["cover_title"])],
            [Paragraph(
                f"Esquema detectado: {_esc(esq['nombre_estandar'])}  |  Base histórica cerrada: Sorteo #{sorteo_base} ({_esc(fecha_base)})<br/>"
                f"Muestra auditada: {esq['muestra_auditada']} sorteos  |  Modelos evaluados: Ensamble Estadístico, LogReg, Random Forest y MLP",
                st["cover_sub"],
            )],
        ],
        colWidths=[7.4 * inch],
    )
    portada.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(C_NAVY)),
        ("LEFTPADDING", (0, 0), (-1, -1), 18),
        ("RIGHTPADDING", (0, 0), (-1, -1), 18),
        ("TOPPADDING", (0, 0), (0, 0), 18),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 18),
        ("LINEBELOW", (0, -1), (-1, -1), 4.0, colors.HexColor(C_AMBER_BAR)),
    ]))
    story.append(portada)
    story.append(Spacer(1, 14))

    # 4 KPIs principales
    mejor_brier_txt = "0.10276"
    veredicto_kpi = "Calibrado al azar"
    if comp:
        g_bal = comp["juegos"]["Baloto"]["balotas"]
        mejor_brier_txt = f"{g_bal['brier_baseline_azar']:.5f}"
        veredicto_kpi = g_bal["ganador_brier_oos"]
    kpis = [
        ("MUESTRA AUDITADA", f"{esq['muestra_auditada']}", "sorteos reales en CSV"),
        ("CAMPANA DE SUMA [P16-P84]", f"{esq['campana_suma'][0]} a {esq['campana_suma'][1]}", f"mediana histórica: {esq['mediana_suma']}"),
        ("BASE BRIER AZAR (01-43)", mejor_brier_txt, "umbral real a batir"),
        ("GANADOR BRIER (BALOTO)", _esc(veredicto_kpi.replace("_", " ")), "prueba fuera de muestra"),
    ]
    fila_kpi = []
    for lbl, val, sub in kpis:
        fila_kpi.append(Table(
            [[Paragraph(lbl, st["kpi_lbl"])], [Paragraph(val, st["kpi_val"])], [Paragraph(sub, st["kpi_sub"])]],
            colWidths=[1.75 * inch],
            style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(C_CARD)),
                ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor(C_BORDER)),
                ("LINEABOVE", (0, 0), (-1, 0), 2.5, colors.HexColor(C_TEAL)),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]),
        ))
    tbl_kpis = Table([fila_kpi], colWidths=[1.85 * inch] * 4)
    tbl_kpis.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    story.append(tbl_kpis)
    story.append(Spacer(1, 14))

    # Dictamen visual en forma de balotas estructuradas
    celdas_balotas = []
    for idx_b, n_b in enumerate(jm["numeros"], 1):
        celdas_balotas.append(Table(
            [[Paragraph(f"POSICIÓN #{idx_b}", st["ball_lbl"])], [Paragraph(f"{n_b:02d}", st["ball_num"])]],
            colWidths=[1.10 * inch],
            style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(C_AMBER_BG)),
                ("BOX", (0, 0), (-1, -1), 1.4, colors.HexColor(C_AMBER)),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]),
        ))
    celdas_balotas.append(Table(
        [[Paragraph("SUPERBALOTA", ParagraphStyle("SBL", fontName=FONT_BOLD, fontSize=6.6, textColor=colors.HexColor(C_WHITE), alignment=TA_CENTER))],
         [Paragraph(f"{jm['sb']:02d}", ParagraphStyle("SBN", fontName=FONT_BOLD, fontSize=13.0, textColor=colors.HexColor(C_WHITE), alignment=TA_CENTER))]],
        colWidths=[1.22 * inch],
        style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(C_TEAL)),
            ("BOX", (0, 0), (-1, -1), 1.4, colors.HexColor(C_NAVY)),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]),
    ))
    tbl_jugada = Table(
        [
            [Paragraph(f"<font color='{C_NAVY}'><b>COMBINACIÓN ESTRUCTURAL FIJADA — SORTEO #{sorteo_obj} ({_esc(dia_obj.upper())})</b></font>", st["h2"])] + [""] * 5,
            celdas_balotas,
            [Paragraph(
                f"<b>Suma total:</b> {jm['suma']} (dentro de {_esc(esq['campana_suma'])})   |   "
                f"<b>Paridad:</b> {_esc(jm['paridad'])}   |   "
                f"<b>Cobertura &gt;{esq['umbral_anti_fechas']} (anti-fechas):</b> {jm['altos']} balotas   |   "
                f"<b>Reservas SB:</b> Op.2 #{jm['sb_alt1']:02d} / Op.3 #{jm['sb_alt2']:02d}",
                st["small"],
            )] + [""] * 5,
        ],
        colWidths=[1.21 * inch] * 5 + [1.35 * inch],
    )
    tbl_jugada.setStyle(TableStyle([
        ("SPAN", (0, 0), (-1, 0)),
        ("SPAN", (0, 2), (-1, 2)),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(C_WHITE)),
        ("BOX", (0, 0), (-1, -1), 1.1, colors.HexColor(C_NAVY)),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor(C_BORDER_LIGHT)),
        ("LINEABOVE", (0, 2), (-1, 2), 0.7, colors.HexColor(C_BORDER_LIGHT)),
        ("ALIGN", (0, 1), (-1, 1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(tbl_jugada)
    story.append(Spacer(1, 14))

    story.append(_caja_explicacion(
        st,
        "NOTA DE RIGOR Y TRANSPARENCIA CIENTÍFICA (POR QUÉ NO PROMETEMOS 98%-100% DE CERTEZA)",
        "En Baloto existen <b>15,401,568 combinaciones equiprobables</b> (962,598 combinaciones de 5 balotas x 16 Superbalotas). "
        "En sorteos físicos independientes ningún modelo matemático puede garantizar qué número caerá ni reducir el azar al 0.1%. "
        "Lo que <b>sí auditamos con rigor verificable (95% de confianza estadística)</b> es: (1) si el bombo muestra sesgos reales frente al azar "
        "uniforme (Chi-cuadrado e intervalos de Wilson), (2) qué modelos sobreajustan en prueba real (Brier Score y factor alpha*) y "
        "(3) el cumplimiento estructural de la combinación elegida frente a la campana empírica histórica.",
        color_borde=C_NAVY,
        color_bg=C_CARD,
    ))
    story.append(Spacer(1, 14))

    # Mapa de lectura (Índice)
    story.append(Paragraph("MAPA DE LECTURA DEL INFORME (10 PÁGINAS)", st["h2"]))
    toc_rows = [
        [Paragraph("Pág.", st["tbl_hdr_c"]), Paragraph("Contenido de la sección", st["tbl_hdr"]), Paragraph("Qué pregunta responde", st["tbl_hdr"])],
        ["2", "Guía explícita de lectura línea por línea", "Qué significa cada sigla, fórmula e indicador que arroja el sistema."],
        ["3", "Integridad del bombo (Chi2) y Benchmark RF vs. MLP", "Qué modelo tuvo menor error real fuera de muestra y cuál sobreajustó."],
        ["4", "Variables Random Forest y Hazard Rate por atraso", "En qué datos se apoya el árbol y si el atraso realmente aumenta la probabilidad."],
        ["5", "Mapa dinámico 2D (OLS vs. Vel.) y Wilson 95%", "Qué balotas se desvían del azar y cómo se mueve cada una sin etiquetas encimadas."],
        ["6-7", "Expedientes individuales Posiciones #1 a #4", "Auditoría uno a uno con métricas, reservas y gráfica de candidatos por posición."],
        ["8", "Posición #5, CDF Posicional y verificación global", "Ubicación percentil exacta de P1-P5 y validación de restricciones combinatorias."],
        ["9", "Expediente Superbalota (01-16) y bitácora feedback", "Auditoría completa de las 16 SB, estado de predicciones ejecutadas y esquema CSV."],
        ["10", "Anexo metodológico y aviso legal comercial", "Protocolo temporal sin fuga de datos, fórmulas base y alcance responsable."],
    ]
    toc_styled = [toc_rows[0]] + [
        [Paragraph(r[0], st["tbl_cell_c"]), Paragraph(f"<b>{_esc(r[1])}</b>", st["tbl_cell"]), Paragraph(_esc(r[2]), st["tbl_cell"])]
        for r in toc_rows[1:]
    ]
    t_toc = Table(toc_styled, colWidths=[0.50 * inch, 3.05 * inch, 3.85 * inch])
    t_toc.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(C_NAVY)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(C_WHITE), colors.HexColor(C_ZEBRA)]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(C_BORDER)),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    t_toc.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    story.append(t_toc)
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PÁGINA 2: GUÍA EXPLÍCITA DE LECTURA LÍNEA POR LÍNEA
    # ------------------------------------------------------------------
    story.append(_bloque_titulo_seccion(
        st, "1", "Guía Explícita de Lectura (Línea por Línea)",
        "Diccionario práctico para entender qué calcula cada métrica y cómo interpretarla correctamente sin tecnicismos opacos.",
    ))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "Cada cifra de este informe proviene de un cálculo reproducible sobre <b>data/historico_baloto.csv</b> usando únicamente datos pasados "
        "anteriores a cada sorteo (<b>lags &lt; t</b>) para evitar fuga de información. La siguiente tabla explica cómo leer cada línea del reporte:",
        st["body"],
    ))

    glosario = [
        ("Score Posicional", "Combina ensamble, MLP, racha/rezago, afinidad del día y afinidad histórica en el puesto k.", "Mayor puntaje indica mayor convergencia interna entre criterios (no es % de acierto).", "Si una reserva supera al titular, revisa la nota de restricción global."),
        ("Cuartil P25-P75 / Mediana", "Rango donde cae el 50% central histórico de los números en esa posición ordenada.", "Ej. Posición #1 suele caer entre 03 y 10; #5 entre 33 y 41.", "Fuera de P10-P90 indica una ubicación atípica."),
        ("Prob. ocupar puesto #k", "Porcentaje de sorteos donde ese número cayó exactamente en el lugar #k al ordenar.", "Mide afinidad posicional real (distinta de salir en cualquier puesto).", "Ayuda a no forzar números altos en P1 o bajos en P5."),
        ("CDF Posicional", "Suma acumulada de probabilidades desde 01 hasta ese número dentro de la posición k.", "50% coincide con la mediana del puesto; 25% = Q1; 75% = Q3.", "Ubica el percentil exacto de la balota fijada."),
        ("Frecuencia e IC Wilson 95%", "Proporción histórica observada + margen de error estadístico binomial al 95%.", "Si el intervalo contiene 11.63% (o 6.25% SB), es variación normal.", "Si queda fuera, puede ser ruido aleatorio o sesgo por vigilar."),
        ("Z-Score Uniforme", "Cuántas desviaciones estándar se separa el conteo observado de lo esperado por azar.", "Entre -1.96 y +1.96 = normal al 95% de confianza.", "Con 43 balotas, ~2 pueden cruzar ±2 solo por casualidad."),
        ("Chi-cuadrado (p-value)", "Prueba global que evalúa si el bombo completo es consistente con salidas uniformes.", "p-value >= 0.05 significa que no hay evidencia de sesgo físico.", "p-value < 0.05 requiere revisión de muestra y fechas."),
        ("Rezago (Gap)", "Cantidad de sorteos consecutivos sin que aparezca la balota antes de hoy.", "0 = cayó en el último sorteo; 15 = lleva 15 sorteos sin salir.", "En sorteos independientes no garantiza un rebote."),
        ("Racha 30s", "Veces que la balota apareció en los últimos 30 sorteos combinados.", "Valor esperado aprox.: 3.5 veces por juego (7.0 combinadas).", "Lectura descriptiva de momentum reciente."),
        ("Hazard Rate por atraso", "Tasa real histórica de salida condicionada a llevar 0-3, 4-8, 9-15 o 16+ s. atrasada.", "Si todas las barras rondan 11.63%, el atraso no altera el riesgo.", "Desmiente con datos la 'ley del número debido'."),
        ("1ra Derivada (Velocidad)", "Frecuencia últimos 15 sorteos menos últimos 30 sorteos (en puntos porcentuales).", "Positivo = ritmo reciente aceleró frente al mes previo.", "Puede revertirse rápido si la muestra es pequeña."),
        ("2da Derivada (Aceleración)", "Cambio de la velocidad actual respecto al bloque de hace 15 sorteos.", "Positivo con velocidad + = impulso sostenido; negativo = freno.", "Mide curvatura del ritmo reciente."),
        ("Pendiente OLS y R2", "Recta de regresión lineal sobre ventanas deslizantes de los últimos 150 sorteos.", "R2 cercano a 0 indica que la recta explica muy poco (ruido).", "Solo tendencias con R2 alto tienen persistencia."),
        ("Integral de Exceso 100s", "Promedio de la suma acumulada (salidas reales menos esperadas) en los últimos 100 sorteos.", "Positiva = promedio acumulado sobre su cuota teórica en el trimestre.", "Sirve como termómetro acumulado, no predicción."),
        ("Brier Score y LogLoss", "Error cuadrático y logarítmico de las probabilidades predichas (menor = mejor).", "En 01-43 azar = 0.10276; en SB 01-16 azar = 0.05859.", "Si un modelo supera al azar, está sobreajustando."),
        ("Factor alpha* (Shrinkage)", "Peso óptimo en [0, 1] que contrae la probabilidad del modelo hacia el azar base.", "alpha*=0.000: el modelo se apaga al prior uniforme por falta de señal.", "Evita picos irreales como 38% en Superbalota."),
    ]
    g_rows = [[Paragraph("Métrica / Campo", st["tbl_hdr"]), Paragraph("Qué mide / Cálculo", st["tbl_hdr"]), Paragraph("Cómo leer el valor", st["tbl_hdr"]), Paragraph("Alerta / Nota", st["tbl_hdr"])]]
    for m, q, l, a in glosario:
        g_rows.append([Paragraph(f"<b>{_esc(m)}</b>", st["tbl_cell"]), Paragraph(_esc(q), st["tbl_cell"]), Paragraph(_esc(l), st["tbl_cell"]), Paragraph(_esc(a), st["tbl_cell"])])
    t_glo = Table(g_rows, colWidths=[1.48 * inch, 2.15 * inch, 2.02 * inch, 1.75 * inch])
    t_glo.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(C_NAVY)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(C_WHITE), colors.HexColor(C_ZEBRA)]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor(C_BORDER)),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.0),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(t_glo)
    story.append(Spacer(1, 10))
    story.append(_caja_explicacion(
        st,
        "REGLA DE ORO PARA LEER TODO EL INFORME",
        "Diferencia siempre dos planos: <b>(a) Calidad predictiva real</b> (qué tan cerca está el Brier Score de superar al azar puro fuera de muestra), y "
        "<b>(b) Calidad estructural</b> (qué tan ordenada y equilibrada es la combinación frente a la campana histórica). "
        "Cuando un modelo entrega una probabilidad cruda alta pero su <b>alpha* = 0.000</b>, este informe te lo advierte de inmediato en rojo "
        "para que tomes decisiones informadas sin confundir ruido con certeza.",
        color_borde=C_TEAL,
        color_bg=C_TEAL_BG,
    ))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PÁGINA 3: INTEGRIDAD DEL BOMBO (CHI2) + BENCHMARK RF VS MLP
    # ------------------------------------------------------------------
    story.append(_bloque_titulo_seccion(
        st, "2", "Integridad del Bombo y Benchmark Estricto (RF vs. MLP vs. LogReg)",
        "Prueba global de uniformidad Chi-cuadrado y evaluación cronológica sin fuga de datos (Train -> Calibración alpha* -> Test).",
    ))
    story.append(Spacer(1, 6))

    if aud:
        story.append(Paragraph("2.1 Prueba global de uniformidad del bombo (Chi-cuadrado)", st["h2"]))
        chi_rows = [[
            Paragraph("Juego / Grupo", st["tbl_hdr"]),
            Paragraph("Muestra", st["tbl_hdr_c"]),
            Paragraph("Chi2", st["tbl_hdr_c"]),
            Paragraph("g.l.", st["tbl_hdr_c"]),
            Paragraph("p-value", st["tbl_hdr_c"]),
            Paragraph("Brier Azar", st["tbl_hdr_c"]),
            Paragraph("alpha* LogReg", st["tbl_hdr_c"]),
            Paragraph("Interpretación directa", st["tbl_hdr"]),
        ]]
        for j in ("Baloto", "Revancha"):
            for grp, nom_g in [("balotas", "Balotas 01-43"), ("superbalota", "SB 01-16")]:
                d = aud["juegos"][j][grp]
                t_u = d["test_uniformidad_chi2"]
                pv = t_u["p_value"]
                pv_txt = f"{pv:.4f}" if pv is not None else "N/D"
                interp = "Consistente con azar" if (pv is not None and pv >= 0.05) else "Revisar desviación"
                chi_rows.append([
                    Paragraph(f"<b>{j} — {nom_g}</b>", st["tbl_cell"]),
                    Paragraph(str(d["muestra_sorteos"]), st["tbl_cell_c"]),
                    Paragraph(f"{t_u['chi2_stat']:.2f}", st["tbl_cell_c"]),
                    Paragraph(str(t_u["grados_libertad"]), st["tbl_cell_c"]),
                    Paragraph(pv_txt, st["tbl_cell_c"]),
                    Paragraph(f"{d['brier_baseline_azar']:.5f}", st["tbl_cell_c"]),
                    Paragraph(f"{d['alpha_shrinkage_optimo']:.3f}", st["tbl_cell_c"]),
                    Paragraph(interp, st["tbl_cell"]),
                ])
        t_chi = Table(chi_rows, colWidths=[1.62 * inch, 0.58 * inch, 0.58 * inch, 0.38 * inch, 0.62 * inch, 0.72 * inch, 0.80 * inch, 2.10 * inch])
        t_chi.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(C_NAVY)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(C_WHITE), colors.HexColor(C_ZEBRA)]),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor(C_BORDER)),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        t_chi.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
        story.append(t_chi)
        story.append(Spacer(1, 6))

    if comp and ruta_brier:
        story.append(Paragraph("2.2 Gráfica comparativa de Brier Score fuera de muestra (4 bloques)", st["h2"]))
        story.append(Image(str(ruta_brier), width=5.15 * inch, height=2.37 * inch))
        story.append(Spacer(1, 4))

        story.append(Paragraph("2.3 Tabla de resultados fuera de muestra (Random Forest vs. MLP vs. LogReg vs. Azar)", st["h2"]))
        b_rows = [[
            Paragraph("Bloque / Modelo", st["tbl_hdr"]),
            Paragraph("BrierRaw", st["tbl_hdr_c"]),
            Paragraph("BrierCal", st["tbl_hdr_c"]),
            Paragraph("Delta Azar", st["tbl_hdr_c"]),
            Paragraph("alpha*", st["tbl_hdr_c"]),
            Paragraph("Métrica Hits", st["tbl_hdr_c"]),
            Paragraph("Top Pred (raw)", st["tbl_hdr_c"]),
        ]]
        notas_ganadores = []
        for j in ("Baloto", "Revancha"):
            for grp, tag in [("balotas", "01-43"), ("superbalota", "01-16")]:
                g = comp["juegos"][j][grp]
                notas_ganadores.append(
                    f"<b>{j} ({tag}):</b> ganador Brier = <b>{_esc(g['ganador_brier_oos'])}</b> "
                    f"(base {g['brier_baseline_azar']:.5f}, test={g['split_temporal']['sorteos_test_oos']}s)."
                )
                for nom in ("RandomForest", "MLP", "LogReg", "Ensamble_RF_MLP"):
                    m = g["modelos"][nom]
                    al_txt = f"{m['alpha_shrinkage']:.3f}" if "alpha_shrinkage" in m else "50/50"
                    if grp == "balotas":
                        hit_txt = f"T5:{m['top5_wf']:.2f} | T10:{m['top10_wf']:.2f}"
                    else:
                        hit_txt = f"T1:{m['top1_pct']:.1f}% | T3:{m['top3_pct']:.1f}%"
                    pred_txt = str(m["top_ranking_raw"][:5 if grp == "balotas" else 3]) if "top_ranking_raw" in m else ("(mix 50/50)" if nom == "Ensamble_RF_MLP" else "-")
                    if m.get("empate_con_azar"):
                        pred_txt += "*"
                    delta = m["delta_brier_cal_vs_azar"]
                    d_col = C_TEAL if delta < 0 else (C_RED if delta > 0.00005 else C_BODY)
                    b_rows.append([
                        Paragraph(f"<b>{j[:3]} {tag}</b> · {nom.replace('Ensamble_RF_MLP', 'Ens. RF+MLP')}", st["tbl_cell"]),
                        Paragraph(f"{m['brier_raw']:.5f}", st["tbl_cell_c"]),
                        Paragraph(f"{m['brier_calibrado']:.5f}", st["tbl_cell_c"]),
                        Paragraph(f"<font color='{d_col}'><b>{delta:+.5f}</b></font>", st["tbl_cell_c"]),
                        Paragraph(al_txt, st["tbl_cell_c"]),
                        Paragraph(hit_txt, st["tbl_cell_c"]),
                        Paragraph(pred_txt, st["tbl_cell_c"]),
                    ])
        t_bench = Table(b_rows, colWidths=[1.72 * inch, 0.65 * inch, 0.65 * inch, 0.72 * inch, 0.50 * inch, 1.48 * inch, 1.68 * inch])
        t_bench.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(C_NAVY)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(C_WHITE), colors.HexColor(C_ZEBRA)]),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor(C_BORDER)),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 2.7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.7),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        t_bench.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 1.0), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.0), ("LEFTPADDING", (0, 0), (-1, -1), 2.5), ("RIGHTPADDING", (0, 0), (-1, -1), 2.5)]))
        story.append(t_bench)
        story.append(Spacer(1, 5))
        story.append(_caja_explicacion(
            st,
            "LECTURA LÍNEA POR LÍNEA DEL BENCHMARK (LO QUE DEMUESTRA ESTE EXPERIMENTO)",
            " • ".join(notas_ganadores) + "<br/>"
            "• <b>Barras rojas en la gráfica:</b> indican sobreajuste en probabilidad cruda (la MLP dispara su error en Superbalota por intentar memorizar ruido de muestra pequeña).<br/>"
            "• <b>Asterisco (*) en la tabla:</b> significa <b>alpha* = 0.000</b>; la calibración contrajo el modelo al azar uniforme porque no demostró señal real en el bloque previo.<br/>"
            "• <b>Azar teórico de referencia:</b> Balotas T5 = <b>0.581</b>, T10 = <b>1.163</b>  |  Superbalota T1 = <b>6.2%</b>, T3 = <b>18.8%</b>.",
            color_borde=C_NAVY,
            color_bg=C_BLUE_BG,
        ))
    else:
        story.append(Paragraph("Ejecuta comparar_rf_vs_mlp.py para incorporar la comparativa completa RF vs. MLP.", st["body"]))

    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PÁGINA 4: VARIABLES RANDOM FOREST + HAZARD RATE POR ATRASO
    # ------------------------------------------------------------------
    story.append(_bloque_titulo_seccion(
        st, "3", "Explicabilidad de Variables (RF) y Tasa de Riesgo por Atraso",
        "Auditoría de qué factores alimentan al Random Forest y prueba empírica de si el tiempo sin salir cambia la probabilidad.",
    ))
    story.append(Spacer(1, 6))

    if comp and ruta_rf_imp:
        story.append(Paragraph("3.1 Importancia de variables en Random Forest (Balotas 01-43)", st["h2"]))
        story.append(Image(str(ruta_rf_imp), width=7.36 * inch, height=2.63 * inch))
        story.append(Spacer(1, 4))

        rf_bal = comp["juegos"]["Baloto"]["balotas"]["rf_top8_variables"][:5]
        rf_rev = comp["juegos"]["Revancha"]["balotas"]["rf_top8_variables"][:5]
        peso_est_b = sum(x["importancia_pct"] for x in comp["juegos"]["Baloto"]["balotas"]["rf_top8_variables"] if x["variable"] in {"f_hist", "b_norm"})
        peso_est_r = sum(x["importancia_pct"] for x in comp["juegos"]["Revancha"]["balotas"]["rf_top8_variables"] if x["variable"] in {"f_hist", "b_norm"})

        t_rf_exp = Table(
            [
                [Paragraph("Indicador", st["tbl_hdr"]), Paragraph("Baloto", st["tbl_hdr_c"]), Paragraph("Revancha", st["tbl_hdr_c"]), Paragraph("Cómo interpretar este hallazgo", st["tbl_hdr"])],
                [Paragraph("<b>Peso estático (f_hist + b_norm)</b>", st["tbl_cell"]), Paragraph(f"<b>{peso_est_b:.1f}%</b>", st["tbl_cell_c"]), Paragraph(f"<b>{peso_est_r:.1f}%</b>", st["tbl_cell_c"]), Paragraph("Alto peso aquí indica que los árboles miran sobre todo conteo acumulado y posición numérica.", st["tbl_cell"])],
                [Paragraph("<b>Top-1 variable RF</b>", st["tbl_cell"]), Paragraph(f"{rf_bal[0]['variable']} ({rf_bal[0]['importancia_pct']}%)", st["tbl_cell_c"]), Paragraph(f"{rf_rev[0]['variable']} ({rf_rev[0]['importancia_pct']}%)", st["tbl_cell_c"]), Paragraph("Primera variable elegida con mayor frecuencia para dividir los nodos.", st["tbl_cell"])],
                [Paragraph("<b>2da y 3ra variables</b>", st["tbl_cell"]), Paragraph(f"{rf_bal[1]['variable']} / {rf_bal[2]['variable']}", st["tbl_cell_c"]), Paragraph(f"{rf_rev[1]['variable']} / {rf_rev[2]['variable']}", st["tbl_cell_c"]), Paragraph("Variables de contexto del sorteo anterior (t-1) o derivadas rezagadas.", st["tbl_cell"])],
            ],
            colWidths=[1.75 * inch, 1.25 * inch, 1.25 * inch, 3.15 * inch],
        )
        t_rf_exp.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(C_NAVY)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(C_WHITE), colors.HexColor(C_ZEBRA)]),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor(C_BORDER)),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(t_rf_exp)
        story.append(Spacer(1, 10))

    if aud and ruta_haz:
        story.append(Paragraph("3.2 Hazard Rate: Probabilidad real de salir según atraso acumulado", st["h2"]))
        story.append(Image(str(ruta_haz), width=7.36 * inch, height=2.44 * inch))
        story.append(Spacer(1, 5))
        hb = aud["juegos"]["Baloto"]["balotas"]["hazard_global_por_gap_pct"]
        hr = aud["juegos"]["Revancha"]["balotas"]["hazard_global_por_gap_pct"]
        story.append(_caja_explicacion(
            st,
            "CÓMO LEER ESTA GRÁFICA (PRUEBA DEL MITO 'YA LE TOCA SALIR')",
            f"• <b>Eje X:</b> Agrupa los sorteos según cuántos juegos llevaba una balota sin aparecer (<i>0-3</i> recién caída hasta <i>16+</i> muy atrasada).<br/>"
            f"• <b>Eje Y:</b> Porcentaje real de veces que efectivamente cayó en el sorteo siguiente dentro de ese grupo.<br/>"
            f"• <b>Baloto (01-43):</b> 0-3s = <b>{hb['0-3']}%</b> | 4-8s = <b>{hb['4-8']}%</b> | 9-15s = <b>{hb['9-15']}%</b> | 16+s = <b>{hb['16+']}%</b> (teórico: 11.63%).<br/>"
            f"• <b>Revancha (01-43):</b> 0-3s = <b>{hr['0-3']}%</b> | 4-8s = <b>{hr['4-8']}%</b> | 9-15s = <b>{hr['9-15']}%</b> | 16+s = <b>{hr['16+']}%</b> (teórico: 11.63%).<br/>"
            f"• <b>Conclusión técnica:</b> Cuando las barras permanecen planas alrededor de la línea punteada, se confirma la <i>propiedad sin memoria</i> "
            f"del sorteo: estar muy rezagada no eleva mágicamente la probabilidad física del próximo lanzamiento.",
            color_borde=C_TEAL,
            color_bg=C_TEAL_BG,
        ))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PÁGINA 5: MAPA CUADRANTE 2D + AUDITORÍA WILSON 95% (43 BALOTAS)
    # ------------------------------------------------------------------
    story.append(_bloque_titulo_seccion(
        st, "4", "Mapa Dinámico del Universo (01-43) e Intervalos de Wilson 95%",
        "Visualización 2D sin etiquetas superpuestas que reemplaza la proyección 3D estática para lectura instantánea en informe impreso.",
    ))
    story.append(Spacer(1, 5))

    if aud and ruta_cuad and ruta_wilson:
        story.append(Image(str(ruta_cuad), width=7.36 * inch, height=3.33 * inch))
        story.append(Spacer(1, 3))
        story.append(_caja_explicacion(
            st,
            "CÓMO LEER EL MAPA DE CUADRANTES (CADA NÚMERO DENTRO DE SU ESFERA)",
            "• <b>Eje X (Tendencia OLS):</b> Derecha = tendencia ligeramente positiva en últimos 150 sorteos; izquierda = negativa.<br/>"
            "• <b>Eje Y (Velocidad 1ra derivada):</b> Arriba = ritmo de últimos 15s mayor al de 30s (subiendo); abajo = perdiendo frecuencia.<br/>"
            "• <b>Cuadrante I (Arriba-Derecha):</b> Impulso y tendencia positivos. <b>II (Arriba-Izquierda):</b> Rebote reciente. "
            "<b>III (Abajo-Izquierda):</b> Desaceleración. <b>IV (Abajo-Derecha):</b> Pausa tras tendencia alcista.<br/>"
            "• <b>Bolas ámbar (P1-P5):</b> Las 5 balotas fijadas de la Jugada Maestra; las flechas fueron separadas automáticamente para evitar colisiones.",
            color_borde=C_AMBER,
            color_bg=C_AMBER_BG,
        ))
        story.append(Spacer(1, 8))
        story.append(Image(str(ruta_wilson), width=7.36 * inch, height=3.18 * inch))
        story.append(Spacer(1, 3))
        story.append(_caja_explicacion(
            st,
            "CÓMO LEER LOS INTERVALOS DE WILSON 95% (BALOTO Y REVANCHA)",
            "• Cada punto indica el porcentaje histórico exacto de la balota y su línea vertical representa el <b>margen de incertidumbre real al 95%</b>.<br/>"
            "• <b>Si la línea cruza 11.63% (verde punteado):</b> la diferencia es ruido estadístico completamente esperado.<br/>"
            "• <b>Puntos rojos:</b> balotas cuyo intervalo no cruza 11.63%. En un universo de 43 balotas x 2 juegos (86 pruebas), "
            "se espera estadísticamente que ~4 puntos caigan fuera solo por azar (tasa de falsos positivos del 5% en pruebas múltiples).",
            color_borde=C_NAVY,
            color_bg=C_CARD,
        ))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PÁGINAS 6 Y 7: EXPEDIENTES INDIVIDUALES POSICIÓN #1 A #4
    # ------------------------------------------------------------------
    exps_pos = estandar["expedientes_6_posiciones"]
    story.append(_bloque_titulo_seccion(
        st, "5", "Expedientes Técnicos Individuales (Posiciones #1 y #2)",
        "Desglose completo de métricas estadísticas, cálculo diferencial, regresión y comparación de candidatos por posición ordenada.",
    ))
    story.append(Spacer(1, 8))
    for idx_p in [0, 1]:
        if idx_p < len(exps_pos):
            story.append(_construir_tarjeta_posicion(st, exps_pos[idx_p], aud, estandar, rutas_pos[exps_pos[idx_p]["posicion_num"]]))
    story.append(PageBreak())

    story.append(_bloque_titulo_seccion(
        st, "5 (Cont.)", "Expedientes Técnicos Individuales (Posiciones #3 y #4)",
        "Cada posición se audita frente a su propio cuartil histórico (P25-P75) para evitar contaminación cruzada entre números bajos y altos.",
    ))
    story.append(Spacer(1, 8))
    for idx_p in [2, 3]:
        if idx_p < len(exps_pos):
            story.append(_construir_tarjeta_posicion(st, exps_pos[idx_p], aud, estandar, rutas_pos[exps_pos[idx_p]["posicion_num"]]))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PÁGINA 8: POSICIÓN #5 + CDF POSICIONAL + FILTROS COMBINATORIOS
    # ------------------------------------------------------------------
    story.append(_bloque_titulo_seccion(
        st, "5 (Cierre)", "Posición #5, Curvas CDF Posicionales y Verificación Estructural",
        "Cierre de las 5 balotas principales con sus percentiles acumulados y validación de reglas de la Jugada Maestra.",
    ))
    story.append(Spacer(1, 6))
    if len(exps_pos) >= 5:
        story.append(_construir_tarjeta_posicion(st, exps_pos[4], aud, estandar, rutas_pos[exps_pos[4]["posicion_num"]]))

    if aud and ruta_cdf:
        story.append(Image(str(ruta_cdf), width=7.36 * inch, height=2.68 * inch))
        story.append(Spacer(1, 4))

    s_min, s_max = esq["campana_suma"]
    altos_ok = jm["altos"] >= 2
    pares = sum(1 for x in jm["numeros"] if x % 2 == 0)
    orden_ok = jm["numeros"] == sorted(jm["numeros"]) and len(set(jm["numeros"])) == len(jm["numeros"])
    suma_ok = s_min <= jm["suma"] <= s_max
    par_ok = pares in (2, 3)

    t_val = Table(
        [
            [Paragraph("Filtro Estructural Auditado", st["tbl_hdr"]), Paragraph("Regla del Estándar", st["tbl_hdr_c"]), Paragraph("Valor en Jugada", st["tbl_hdr_c"]), Paragraph("Estado", st["tbl_hdr_c"])],
            [Paragraph("<b>Orden estricto creciente</b>", st["tbl_cell"]), Paragraph("b1 &lt; b2 &lt; b3 &lt; b4 &lt; b5 sin repetidos", st["tbl_cell_c"]), Paragraph(_esc(nums_u), st["tbl_cell_c"]), Paragraph(f"<font color='{C_TEAL if orden_ok else C_RED}'><b>{'CUMPLE' if orden_ok else 'REVISAR'}</b></font>", st["tbl_cell_c"])],
            [Paragraph("<b>Campana empírica de suma</b>", st["tbl_cell"]), Paragraph(f"Percentiles [P16-P84]: [{s_min} - {s_max}]", st["tbl_cell_c"]), Paragraph(str(jm["suma"]), st["tbl_cell_c"]), Paragraph(f"<font color='{C_TEAL if suma_ok else C_RED}'><b>{'CUMPLE' if suma_ok else 'REVISAR'}</b></font>", st["tbl_cell_c"])],
            [Paragraph("<b>Balance par / impar</b>", st["tbl_cell"]), Paragraph("2P/3I o 3P/2I (evita 5P o 5I)", st["tbl_cell_c"]), Paragraph(_esc(jm["paridad"]), st["tbl_cell_c"]), Paragraph(f"<font color='{C_TEAL if par_ok else C_RED}'><b>{'CUMPLE' if par_ok else 'REVISAR'}</b></font>", st["tbl_cell_c"])],
            [Paragraph("<b>Cobertura anti-fechas</b>", st["tbl_cell"]), Paragraph(f"Al menos 2 balotas &gt; {esq['umbral_anti_fechas']}", st["tbl_cell_c"]), Paragraph(f"{jm['altos']} balotas", st["tbl_cell_c"]), Paragraph(f"<font color='{C_TEAL if altos_ok else C_RED}'><b>{'CUMPLE' if altos_ok else 'REVISAR'}</b></font>", st["tbl_cell_c"])],
        ],
        colWidths=[2.05 * inch, 2.35 * inch, 1.80 * inch, 1.20 * inch],
    )
    t_val.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(C_NAVY)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(C_WHITE), colors.HexColor(C_ZEBRA)]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor(C_BORDER)),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(t_val)
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PÁGINA 9: EXPEDIENTE #6 SUPERBALOTA + FEEDBACK + ESTÁNDAR CSV
    # ------------------------------------------------------------------
    story.append(_bloque_titulo_seccion(
        st, "6", "Expediente Superbalota (01-16), Bitácora Feedback y Esquema",
        "Auditoría completa equivalente para la balota de control máximo, seguimiento de predicciones reales y estándar multi-lotería.",
    ))
    story.append(Spacer(1, 5))

    sb_e = estandar["expediente_superbalota"]
    if aud and ruta_sb:
        story.append(Image(str(ruta_sb), width=5.40 * inch, height=1.90 * inch))
        story.append(Spacer(1, 4))

    sb_rows = [[
        Paragraph("SB", st["tbl_hdr_c"]),
        Paragraph("Score", st["tbl_hdr_c"]),
        Paragraph("Frec. / Wilson 95% (Bal | Rev)", st["tbl_hdr"]),
        Paragraph("Gap (B|R)", st["tbl_hdr_c"]),
        Paragraph("LogReg Cal.", st["tbl_hdr_c"]),
        Paragraph("MLP Calibrada (B|R)", st["tbl_hdr_c"]),
        Paragraph("Justificación / Alerta", st["tbl_hdr"]),
    ]]
    solo_mlp = "ensamble" not in str(sb_e["justificacion"]).lower()
    for c_sb in sb_e["top5_candidatos_sb"]:
        sn = int(c_sb["numero"])
        rol = " [TITULAR]" if sn == int(sb_e["numero_fijado"]) else ""
        if aud:
            eb = aud["juegos"]["Baloto"]["superbalota"]["expedientes_por_numero"][str(sn)]
            er = aud["juegos"]["Revancha"]["superbalota"]["expedientes_por_numero"][str(sn)]
            w_txt = f"B:{eb['frec_pct']}% {eb['wilson_95_pct']} | R:{er['frec_pct']}% {er['wilson_95_pct']}"
            g_txt = f"{eb['gap_actual']} | {er['gap_actual']}"
            lr_txt = f"{eb['prob_logreg_calibrada_pct']}% | {er['prob_logreg_calibrada_pct']}%"
        else:
            w_txt, g_txt, lr_txt = "N/D", "N/D", "N/D"
        sobreaj = max(float(c_sb["prob_mlp_bal"]), float(c_sb["prob_mlp_rev"])) >= 15.0
        mlp_color = C_RED if sobreaj else C_BODY
        sb_rows.append([
            Paragraph(f"<b>#{sn:02d}{rol}</b>", st["tbl_cell_c"]),
            Paragraph(f"{c_sb['score_posicional']:.1f}", st["tbl_cell_c"]),
            Paragraph(w_txt, st["tbl_cell"]),
            Paragraph(g_txt, st["tbl_cell_c"]),
            Paragraph(lr_txt, st["tbl_cell_c"]),
            Paragraph(f"<font color='{mlp_color}'><b>{c_sb['prob_mlp_bal']}% | {c_sb['prob_mlp_rev']}%</b></font>", st["tbl_cell_c"]),
            Paragraph(_esc(str(c_sb["justificacion"]).split(" | MLP SB (")[0] + " | MLP SB" if " | MLP SB (" in str(c_sb["justificacion"]) else ( "MLP SB" if str(c_sb["justificacion"]).startswith("MLP SB (") else str(c_sb["justificacion"]) )), st["tbl_cell"]),
        ])
    t_sb = Table(sb_rows, colWidths=[0.80 * inch, 0.44 * inch, 1.94 * inch, 0.56 * inch, 0.82 * inch, 1.12 * inch, 1.72 * inch])
    t_sb.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(C_NAVY)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(C_WHITE), colors.HexColor(C_ZEBRA)]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor(C_BORDER)),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    t_sb.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 1.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2), ("LEFTPADDING", (0, 0), (-1, -1), 2.5), ("RIGHTPADDING", (0, 0), (-1, -1), 2.5)]))
    story.append(t_sb)
    story.append(Spacer(1, 5))

    nota_sb_extra = (
        "<b>Diagnóstico de origen SB:</b> El puntaje titular provino exclusivamente de la MLP (el ensamble no aportó puntos en esta corrida); "
        "la columna muestra <i>MLP Calibrada</i> (contraída con alpha* hacia 6.25%). Solo valores en rojo (&gt;=15%) alertarían sobreajuste residual extremo frente a <i>LogReg Cal.</i>"
        if solo_mlp else
        "<b>Diagnóstico de origen SB:</b> Convergencia combinada entre Ensamble Estadístico y MLP. Esta tabla muestra probabilidades ya <b>calibradas</b> "
        "(contraídas con alpha* hacia el prior 6.25%); solo valores en rojo (&gt;=15%) alertarían sobreajuste residual extremo."
    )
    story.append(_caja_explicacion(st, "VERIFICACIÓN CRÍTICA DE LA SUPERBALOTA", nota_sb_extra, color_borde=C_RED, color_bg=C_RED_BG))
    story.append(Spacer(1, 5))

    # Bitácora de aprendizaje (feedback real)
    _bf = aud.get("bitacora_feedback") if aud else None
    _det_fb = _bf.get("detalle", []) if _bf else []
    _n_eval = int(_bf.get("evaluadas", len(_det_fb))) if _bf else 0
    _n_most = min(8, len(_det_fb))
    _tit_61 = (
        f"6.1 Bucle de aprendizaje — últimas {_n_most} de {_n_eval} jugadas evaluadas (MySQL / CSV)"
        if _n_eval > _n_most else
        "6.1 Bucle de aprendizaje con predicciones ejecutadas (MySQL / bitacora_seguimiento.csv)"
    )
    story.append(Paragraph(_tit_61, st["h2"]))
    if _bf:
        _resumen_fb = ""
        if _n_eval > 0 and _det_fb:
            _prom_ac = sum(int(d.get("aciertos_balotas", 0)) for d in _det_fb) / len(_det_fb)
            _mejor_ac = max(int(d.get("aciertos_balotas", 0)) for d in _det_fb)
            _sb_ok = sum(1 for d in _det_fb if d.get("sb_acertada"))
            _s_uniq = len({d.get("sorteo") for d in _det_fb if d.get("sorteo") is not None})
            _resumen_fb = (
                f"  |  <b>Resumen acumulado:</b> {_s_uniq} sorteos, prom. {_prom_ac:.2f} balotas/jugada "
                f"(azar 0.58), mejor {_mejor_ac}/5, SB acertadas {_sb_ok}/{len(_det_fb)}."
            )
            fb_rows = [[Paragraph("Sorteo", st["tbl_hdr_c"]), Paragraph("Juego", st["tbl_hdr_c"]), Paragraph("Aciertos", st["tbl_hdr_c"]), Paragraph("Números acertados", st["tbl_hdr"]), Paragraph("SB Acertada", st["tbl_hdr_c"])]]
            for d in _det_fb[-8:]:
                _raw_n = d.get("numeros_acertados")
                if isinstance(_raw_n, (list, tuple)):
                    _nums_txt = ", ".join(f"{int(x):02d}" for x in _raw_n) if _raw_n else "—"
                else:
                    _s_raw = str(_raw_n).strip()
                    _nums_txt = "—" if _s_raw in ("", "[]", "None") else _s_raw
                fb_rows.append([
                    Paragraph(f"#{d['sorteo']}", st["tbl_cell_c"]),
                    Paragraph(_esc(d["juego"]), st["tbl_cell_c"]),
                    Paragraph(str(d["aciertos_balotas"]), st["tbl_cell_c"]),
                    Paragraph(_esc(_nums_txt), st["tbl_cell"]),
                    Paragraph("SI" if d["sb_acertada"] else "NO", st["tbl_cell_c"]),
                ])
            t_fb = Table(fb_rows, colWidths=[0.85 * inch, 1.15 * inch, 0.85 * inch, 3.35 * inch, 1.20 * inch])
            t_fb.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(C_TEAL)),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(C_WHITE), colors.HexColor(C_ZEBRA)]),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor(C_BORDER)),
                ("PADDING", (0, 0), (-1, -1), 3),
            ]))
            t_fb.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 1.1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.1)]))
            story.append(t_fb)
            story.append(Spacer(1, 2))
        story.append(Paragraph(
            f"<b>Estado actual:</b> Registradas: {_bf.get('total_registradas', 0)}  |  Evaluadas: {_n_eval}"
            f"{_resumen_fb} {_esc(_bf.get('peso_adaptativo_nota', ''))} "
            "Registro manual/automático en <b>MySQL (seguimiento_sorteos)</b> / <b>reports/bitacora_seguimiento.csv</b>.",
            st["small"],
        ))
    story.append(Spacer(1, 5))

    # Estándar comercial multi-lotería
    _h62 = Paragraph("6.2 Esquema comercial auto-detectado (compatible con cualquier CSV de lotería)", st["h2"])
    t_esq = Table(
        [
            [Paragraph("Parámetro del Estándar", st["tbl_hdr"]), Paragraph("Valor auto-detectado", st["tbl_hdr_c"]), Paragraph("Aplicación multi-lotería", st["tbl_hdr"])],
            [Paragraph("Cantidad de balotas principales", st["tbl_cell"]), Paragraph(str(esq["num_balotas"]), st["tbl_cell_c"]), Paragraph("Se recalcula automáticamente al cargar Powerball, MegaMillions, Melate, etc.", st["tbl_cell"])],
            [Paragraph("Rango balotas / Rango extra (SB)", st["tbl_cell"]), Paragraph(f"{esq['rango_balota']}  |  SB {esq['rango_sb']}", st["tbl_cell_c"]), Paragraph("Ajusta las probabilidades uniformes base (p0 = K/N) y la prueba Chi2.", st["tbl_cell"])],
            [Paragraph("Campana empírica [P16-P84] / Mediana", st["tbl_cell"]), Paragraph(f"{esq['campana_suma']}  |  Med. {esq['mediana_suma']}", st["tbl_cell_c"]), Paragraph("Determina el filtro central sin valores fijos escritos a mano.", st["tbl_cell"])],
            [Paragraph("Umbral cobertura anti-fechas", st["tbl_cell"]), Paragraph(f"&gt; {esq['umbral_anti_fechas']}", st["tbl_cell_c"]), Paragraph("Aplica 31 cuando el bombo supera 31; en otros juegos usa 70% del rango.", st["tbl_cell"])],
        ],
        colWidths=[2.35 * inch, 1.55 * inch, 3.50 * inch],
    )
    t_esq.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(C_NAVY)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(C_WHITE), colors.HexColor(C_ZEBRA)]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor(C_BORDER)),
        ("PADDING", (0, 0), (-1, -1), 4.5),
    ]))
    t_esq.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 2.0), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0)]))
    story.append(KeepTogether([_h62, t_esq]))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PÁGINA 10: ANEXO METODOLÓGICO COMPLETO Y AVISO DE TRANSPARENCIA
    # ------------------------------------------------------------------
    story.append(_bloque_titulo_seccion(
        st, "7", "Anexo Metodológico, Protocolo sin Fuga y Aviso Legal",
        "Documentación técnica reproducible para auditoría comercial y explicación detallada del diseño experimental.",
    ))
    story.append(Spacer(1, 8))

    bloques_anexo = [
        ("1. Protocolo cronológico de validación (cero fuga de datos)",
         "A diferencia de ejemplos básicos que mezclan sorteos al azar (train_test_split) o usan estadísticas del mismo sorteo que intentan predecir, "
         "ML.Millonario ordena el histórico cronológicamente y divide el tiempo en tres bloques estrictos: <b>Entrenamiento</b> -> <b>Calibración alpha*</b> "
         "(80 sorteos en benchmark Secc. 2) -> <b>Prueba intocable Walk-Forward</b> (40 sorteos; la MLP productiva evalúa bloques expansivos de 75 sorteos). Todas las variables de frecuencia, rezago, derivadas y estadísticas de contexto "
         "(suma, media, std, mínimo, máximo, rango y mediana) se calculan exclusivamente con información anterior al sorteo objetivo (&lt; t)."),
        ("2. Calibración analítica de Brier (contracción hacia el azar uniforme)",
         "Para evitar falsas certezas cuando un modelo sobreajusta, se resuelve la derivada del error Brier respecto a alpha: "
         "<b>p_cal = p0 + alpha* (p_raw - p0)</b>, acotando alpha* al intervalo [0, 1]. Cuando un modelo no aporta ventaja real sobre la probabilidad base p0 "
         "(11.63% para balotas o 6.25% para Superbalota), alpha* desciende a 0.000 y devuelve el modelo al equilibrio teórico."),
        ("3. Cálculo diferencial e integral discreto aplicado a series de sorteos",
         "• <b>1ra derivada (velocidad):</b> diferencia entre frecuencia en ventana corta (15s) y media (30s).<br/>"
         "• <b>2da derivada (aceleración):</b> variación de la velocidad respecto al bloque desplazado 15 sorteos atrás.<br/>"
         "• <b>Regresión OLS:</b> pendiente y R2 sobre bloques móviles de los últimos 150 sorteos.<br/>"
         "• <b>Integral empírica (CDF posicional):</b> probabilidad acumulada F_k(x) = suma P(X_(k) &lt;= x) para cada posición ordenada.<br/>"
         "• <b>Integral de exceso (100s):</b> promedio de la suma acumulada (salidas reales menos cuota esperada uniforme) en los últimos 100 sorteos."),
        ("4. Arquitectura evolutiva de aprendizaje (Bitácora -> Hedge)",
         "A medida que el usuario registra predicciones ejecutadas en <b>MySQL (seguimiento_sorteos)</b> / <b>reports/bitacora_seguimiento.csv</b> y los sorteos oficiales ingresan al CSV, "
         "el sistema audita cada predicción real y mide el error acumulado. Mientras el tamaño muestral ejecutado sea menor a N=20, se mantiene "
         "amortiguación fuerte hacia el prior uniforme para no premiar rachas de suerte aisladas; superado ese umbral, es viable activar pesos adaptativos Hedge."),
        ("5. Aviso de transparencia y uso responsable",
         "Este informe es una herramienta de <b>analítica estadística descriptiva, auditoría de modelos de Machine Learning y verificación combinatoria</b>. "
         "Cada sorteo de lotería física es un evento independiente sujeto al azar; las simulaciones, scores y combinaciones presentadas no aseguran resultados "
         "futuros ni sustituyen el criterio financiero responsable. Úsese con fines analíticos, educativos y de entretenimiento informado."),
    ]
    for tit, body_txt in bloques_anexo:
        story.append(_caja_explicacion(st, tit, body_txt, color_borde=C_NAVY_SOFT, color_bg=C_CARD))
        story.append(Spacer(1, 8))

    # Ficha de cierre / versión
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=0.9, color=colors.HexColor(C_BORDER)))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"<b>Edición generada para Sorteo #{sorteo_obj} ({_esc(dia_obj)})</b>  |  "
        f"Base CSV: {esq['muestra_auditada']} sorteos cerrados en #{sorteo_base} ({_esc(fecha_base)})  |  "
        f"Fuentes integradas: diagnostico_ml.json, diagnostico_mlp.json, diagnostico_estandar.json, auditoria_profunda.json, comparativa_rf_mlp.json.",
        st["small"],
    ))

    # Construir PDF y limpiar temporales
    doc.build(story, onFirstPage=_pintar_lienzo_editorial, onLaterPages=_pintar_lienzo_editorial)
    for p_img in imgs_limpiar:
        if p_img.exists():
            p_img.unlink()
    try:
        carpeta_imgs.rmdir()
    except OSError:
        pass
    return ruta_pdf
