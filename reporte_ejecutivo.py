import json
from pathlib import Path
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
from motor_estandar_loteria import ejecutar_motor_estandar

BG_USD_PAGE = "#051610"
BG_USD_CARD = "#09241b"
BG_USD_HEADER = "#0d3528"
BORDER_ESMERALDA = "#00c853"
TEXT_BLANCO = "#f1f5f9"
TEXT_ESMERALDA = "#00f59b"
TEXT_DORADO = "#fde047"
TEXT_CELESTE = "#38bdf8"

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
    margen = 0.30 * inch
    canvas.setStrokeColor(colors.HexColor("#114b38"))
    canvas.setLineWidth(1.0)
    canvas.rect(margen, margen, ancho - 2 * margen, alto - 2 * margen, stroke=1, fill=0)
    canvas.setFont(FONT_ITALIC, 7.8)
    canvas.setFillColor(colors.HexColor("#6ee7b7"))
    canvas.drawString(0.50 * inch, 0.40 * inch, "ML.MILLONARIO — FICHA TÉCNICA EXHAUSTIVA POSICIONAL Y ESPACIO 3D")
    canvas.drawRightString(ancho - 0.50 * inch, 0.40 * inch, f"Página {doc.page}")
    canvas.restoreState()


def construir_figura_3d_web(estandar: dict) -> go.Figure:
    """Gráfico 3D interactivo (WebGL) con selector para fijar cada posición (Pos. 1 a 5)."""
    univ = estandar["universo_3d"]
    elegidas = set(estandar["jugada_maestra"]["numeros"])
    exps = estandar["expedientes_6_posiciones"]

    otros = [u for u in univ if u["balota"] not in elegidas]
    fijadas = [u for u in univ if u["balota"] in elegidas]

    fig = go.Figure()

    # Trazas 0 y 1: Vista global (Universo completo + 5 Balotas Fijadas)
    fig.add_trace(go.Scatter3d(
        x=[u["x_rezago"] for u in otros],
        y=[u["y_racha30"] for u in otros],
        z=[u["z_prob_mlp"] for u in otros],
        mode="markers+text",
        text=[u["etiqueta"] for u in otros],
        textposition="top center",
        textfont=dict(size=9, color="#94a3b8"),
        marker=dict(size=5, color="#1e40af", opacity=0.45),
        name="Universo 43 Balotas",
    ))

    fig.add_trace(go.Scatter3d(
        x=[u["x_rezago"] for u in fijadas],
        y=[u["y_racha30"] for u in fijadas],
        z=[u["z_prob_mlp"] for u in fijadas],
        mode="markers+text",
        text=[f"P{estandar['jugada_maestra']['numeros'].index(u['balota'])+1}: #{u['balota']:02d}" for u in fijadas],
        textposition="top center",
        textfont=dict(size=12, color="#fde047"),
        marker=dict(size=11, color="#00f59b", line=dict(color="#fde047", width=2)),
        name="5 Balotas Fijadas (P1–P5)",
    ))

    # Trazas 2..6: Vista dedicada al fijar cada Posición 1 a 5
    for exp in exps:
        cands_nums = {c["numero"] for c in exp["top5_candidatos_posicion"]}
        fij_num = exp["numero_fijado"]
        pts_pos = [u for u in univ if u["balota"] in cands_nums]
        fig.add_trace(go.Scatter3d(
            x=[u["x_rezago"] for u in pts_pos],
            y=[u["y_racha30"] for u in pts_pos],
            z=[u["z_prob_mlp"] for u in pts_pos],
            mode="markers+text",
            text=[
                f"FIJADA #{u['balota']:02d}" if u["balota"] == fij_num else f"Alt #{u['balota']:02d}"
                for u in pts_pos
            ],
            textposition="top center",
            textfont=dict(size=12, color="#00f59b"),
            marker=dict(
                size=[14 if u["balota"] == fij_num else 8 for u in pts_pos],
                color=["#fde047" if u["balota"] == fij_num else "#38bdf8" for u in pts_pos],
            ),
            name=f"Posición #{exp['posicion_num']} (Fijada #{fij_num:02d})",
            visible=False,
        ))

    botones = [
        dict(label="🌐 Vista Global 3D (5 Balotas)", method="update", args=[{"visible": [True, True, False, False, False, False, False]}]),
    ]
    for idx, exp in enumerate(exps):
        vis = [False] * 7
        vis[2 + idx] = True
        botones.append(
            dict(
                label=f"🎯 Fijar Posición #{exp['posicion_num']} (#{exp['numero_fijado']:02d})",
                method="update",
                args=[{"visible": vis}],
            )
        )

    fig.update_layout(
        title="Espacio 3D de Convergencia Multimotor (Selector por Balota Fijada)",
        updatemenus=[dict(
            type="buttons", direction="right", x=0.0, y=1.14,
            bgcolor="#0d3528", font=dict(color="#fde047", size=11),
            buttons=botones,
        )],
        scene=dict(
            xaxis=dict(title="Eje X: Rezago (Sorteos)", backgroundcolor="#051610", gridcolor="#14532d"),
            yaxis=dict(title="Eje Y: Racha 30s", backgroundcolor="#051610", gridcolor="#14532d"),
            zaxis=dict(title="Eje Z: Prob. MLP (%)", backgroundcolor="#051610", gridcolor="#14532d"),
        ),
        paper_bgcolor="rgba(5,22,16,0.95)",
        font=dict(color="#f1f5f9"),
        height=470,
        margin=dict(l=10, r=10, t=85, b=10),
    )
    return fig


def construir_figura_3d_isometrica_pdf(estandar: dict) -> go.Figure:
    """Render 3D isométrico vectorial de alta nitidez (sin dependencia WebGL) para el PDF."""
    univ = estandar["universo_3d"]
    elegidas = estandar["jugada_maestra"]["numeros"]

    def proy_iso(x_gap: float, y_racha: float, z_prob: float) -> tuple[float, float]:
        # Proyección isométrica calibrada: X=Rezago, Y=Racha, Z=Probabilidad MLP
        xi = (x_gap / 60.0) * 10.0 - (y_racha / 12.0) * 4.5
        yi = (z_prob / 35.0) * 10.0 + (y_racha / 12.0) * 3.2
        return xi, yi

    fig = go.Figure()

    # Cuadrícula base 3D isométrica
    for gx in [0, 20, 40, 60]:
        p0 = proy_iso(gx, 0, 0)
        p1 = proy_iso(gx, 12, 0)
        fig.add_trace(go.Scatter(x=[p0[0], p1[0]], y=[p0[1], p1[1]], mode="lines", line=dict(color="#134e4a", width=1, dash="dot"), showlegend=False))
    for gy in [0, 4, 8, 12]:
        p0 = proy_iso(0, gy, 0)
        p1 = proy_iso(60, gy, 0)
        fig.add_trace(go.Scatter(x=[p0[0], p1[0]], y=[p0[1], p1[1]], mode="lines", line=dict(color="#134e4a", width=1, dash="dot"), showlegend=False))

    # Universo de balotas no elegidas
    otros = [u for u in univ if u["balota"] not in elegidas]
    coords_o = [proy_iso(u["x_rezago"], u["y_racha30"], u["z_prob_mlp"]) for u in otros]
    fig.add_trace(go.Scatter(
        x=[c[0] for c in coords_o],
        y=[c[1] for c in coords_o],
        mode="markers+text",
        text=[f"{u['balota']:02d}" for u in otros],
        textposition="top center",
        textfont=dict(size=8, color="#64748b"),
        marker=dict(size=7, color="#1e3a8a", opacity=0.55),
        name="Universo 43 Balotas",
    ))

    # 5 Balotas Fijadas con líneas verticales de caída 3D al plano base (Z=0)
    for pos_idx, b_num in enumerate(elegidas, 1):
        u = next(item for item in univ if item["balota"] == b_num)
        x_top, y_top = proy_iso(u["x_rezago"], u["y_racha30"], u["z_prob_mlp"])
        x_bot, y_bot = proy_iso(u["x_rezago"], u["y_racha30"], 0)
        fig.add_trace(go.Scatter(
            x=[x_bot, x_top], y=[y_bot, y_top],
            mode="lines", line=dict(color="#fde047", width=1.6, dash="dash"),
            showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=[x_top], y=[y_top],
            mode="markers+text",
            text=[f"P{pos_idx}: #{b_num:02d} ({u['z_prob_mlp']}%)"],
            textposition="top center",
            textfont=dict(size=10, color="#fde047"),
            marker=dict(size=15, color="#00f59b", line=dict(color="#fde047", width=2)),
            name=f"Posición #{pos_idx}: #{b_num:02d}",
        ))

    fig.update_layout(
        title="Proyección Espacial 3D: Eje X (Rezago) × Eje Y (Racha 30s) × Eje Z (Probabilidad MLP %)",
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False, title="← Mayor Racha (Eje Y)   |   Mayor Rezago / Gap (Eje X) →"),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, title="Altura Eje Z: Probabilidad Neuronal MLP (%) ↑"),
        paper_bgcolor=BG_USD_PAGE,
        plot_bgcolor=BG_USD_CARD,
        font=dict(color=TEXT_BLANCO, family="Georgia, Times New Roman, serif"),
        margin=dict(l=35, r=25, t=44, b=38),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=8)),
    )
    return fig


def construir_micro_grafica_posicion(exp: dict) -> go.Figure:
    """Micro-gráfica de barras horizontales comparando los 5 candidatos de una posición específica."""
    cands = exp["top5_candidatos_posicion"][::-1]
    fijado = exp["numero_fijado"]
    etiquetas = [f"#{c['numero']:02d} ({c['prob_ocupar_posicion_pct']}% pos)" for c in cands]
    valores = [c["score_posicional"] for c in cands]
    colores = ["#fde047" if c["numero"] == fijado else "#00c853" for c in cands]

    fig = go.Figure(data=[go.Bar(
        x=valores, y=etiquetas, orientation="h",
        marker_color=colores,
        text=[f"{v} pts" for v in valores],
        textposition="outside",
    )])
    fig.update_layout(
        title=f"Candidatos {exp['titulo']} (Fijada: #{fijado:02d})",
        xaxis=dict(range=[0, max(valores) * 1.25], showgrid=False, title="Score Posicional"),
        yaxis=dict(showgrid=False),
        paper_bgcolor=BG_USD_CARD,
        plot_bgcolor=BG_USD_CARD,
        font=dict(color=TEXT_BLANCO, size=9, family="Georgia, Times New Roman, serif"),
        margin=dict(l=85, r=35, t=32, b=24),
    )
    return fig


def generar_ficha_html(reporte: dict) -> str:
    estandar = ejecutar_motor_estandar(reporte)
    jm = estandar["jugada_maestra"]
    esq = estandar["esquema_estandar"]
    sorteo_obj = int(reporte["ultimo_sorteo_base"]) + 1
    dia_obj = reporte["proximo_dia_objetivo"]
    nums_u = " - ".join(f"{n:02d}" for n in jm["numeros"])

    fig_3d_html = construir_figura_3d_web(estandar).to_html(full_html=False, include_plotlyjs=False)

    tarjetas_pos = []
    for exp in estandar["expedientes_6_posiciones"]:
        tarjetas_pos.append(
            f"<div style='background:#09241b;border:1px solid #14532d;border-radius:8px;padding:10px;'>"
            f"<div style='color:#00f59b;font-weight:700;font-size:0.92rem;'>{exp['titulo']} • Cuartil {exp['rango_cuartil_p25_p75']}</div>"
            f"<div style='margin:4px 0;font-size:1.05rem;color:#fde047;font-weight:700;'>"
            f"Fijada: #{exp['numero_fijado']:02d} ({exp['score_posicional']} pts)</div>"
            f"<div style='font-size:0.82rem;color:#cbd5e1;'>"
            f"• <strong>Reservas Posicionales:</strong> Op.2: <strong>#{exp['opcion_2']:02d}</strong> | Op.3: <strong>#{exp['opcion_3']:02d}</strong><br/>"
            f"• <strong>Exactitud Posicional:</strong> {exp['prob_ocupar_posicion_pct']}% ocupa puesto #{exp['posicion_num']} | Mediana: #{exp['mediana_historica']:02d}<br/>"
            f"• <strong>MLP Neuronal:</strong> Baloto {exp['prob_mlp_bal']}% / Revancha {exp['prob_mlp_rev']}% | Rezago: {exp['gap_prom']}s | Racha 30s: {exp['racha_30']}<br/>"
            f"• <strong>Criterio:</strong> {exp['justificacion']}"
            f"</div></div>"
        )

    sb_e = estandar["expediente_superbalota"]
    tarjetas_pos.append(
        f"<div style='background:#09241b;border:1px solid #fde047;border-radius:8px;padding:10px;'>"
        f"<div style='color:#fde047;font-weight:700;font-size:0.92rem;'>{sb_e['titulo']}</div>"
        f"<div style='margin:4px 0;font-size:1.05rem;color:#00f59b;font-weight:700;'>"
        f"Fijada: #{sb_e['numero_fijado']:02d} ({sb_e['score_posicional']} pts)</div>"
        f"<div style='font-size:0.82rem;color:#cbd5e1;'>"
        f"• <strong>Reservas SB:</strong> Op.2: <strong>#{sb_e['opcion_2']:02d}</strong> | Op.3: <strong>#{sb_e['opcion_3']:02d}</strong><br/>"
        f"• <strong>MLP Superbalota:</strong> Baloto {sb_e['prob_mlp_bal']}% / Revancha {sb_e['prob_mlp_rev']}%<br/>"
        f"• <strong>Criterio:</strong> {sb_e['justificacion']}"
        f"</div></div>"
    )

    grid_6 = (
        "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:10px;margin-top:10px;'>"
        + "".join(tarjetas_pos)
        + "</div>"
    )

    return (
        f"<div class='conclusion-box conc-esmeralda' style='margin-top:10px;border:1.5px solid #ffd700;'>"
        f"<strong style='color:#ffd700;'>🏆 MOTOR ESTÁNDAR COMERCIAL — EXPEDIENTE EXHAUSTIVO SORTEO #{sorteo_obj} ({dia_obj.upper()}):</strong><br/>"
        f"• <strong>Esquema Detectado:</strong> {esq['nombre_estandar']} | Muestra: <strong>{esq['muestra_auditada']} sorteos</strong> | "
        f"Campana Empírica [P16–P84]: <strong>{esq['campana_suma']}</strong><br/>"
        f"• <strong>Jugada Maestra Fijada:</strong> <code style='font-size:1.1rem;border-color:#ffd700;color:#ffd700;'>{nums_u}</code> + SB "
        f"<strong style='color:#ffd700;font-size:1.1rem;'>{jm['sb']:02d}</strong> "
        f"(Suma: <strong>{jm['suma']}</strong> | Paridad: <strong>{jm['paridad']}</strong> | &gt;{esq['umbral_anti_fechas']}: <strong>{jm['altos']}</strong>)"
        f"{grid_6}"
        f"<div style='margin-top:12px;'>{fig_3d_html}</div>"
        f"</div>"
    )


def generar_ficha_texto(reporte: dict) -> str:
    estandar = ejecutar_motor_estandar(reporte)
    jm = estandar["jugada_maestra"]
    sorteo_base = int(reporte["ultimo_sorteo_base"])
    sorteo_obj = sorteo_base + 1
    dia_obj = reporte["proximo_dia_objetivo"]
    nums_u = " - ".join(f"{n:02d}" for n in jm["numeros"])
    out = [
        "==========================================================================",
        f" FICHA TÉCNICA EXHAUSTIVA POSICIONAL — SORTEO #{sorteo_obj} ({dia_obj.upper()})",
        f" Base auditada: Sorteo #{sorteo_base} ({reporte['fecha_ultimo_sorteo']})",
        "==========================================================================",
        f"🏆 JUGADA MAESTRA FIJADA: {nums_u} | SB {jm['sb']:02d} (Suma {jm['suma']}, {jm['paridad']})",
    ]
    for exp in estandar["expedientes_6_posiciones"]:
        out.append(
            f"  • {exp['titulo']} {exp['rango_cuartil_p25_p75']} -> Fijada #{exp['numero_fijado']:02d} "
            f"({exp['score_posicional']} pts, Prob Pos: {exp['prob_ocupar_posicion_pct']}%) | "
            f"Op.2: #{exp['opcion_2']:02d} | Op.3: #{exp['opcion_3']:02d}"
        )
    sb_e = estandar["expediente_superbalota"]
    out.append(
        f"  • {sb_e['titulo']} -> Fijada #{sb_e['numero_fijado']:02d} ({sb_e['score_posicional']} pts) | "
        f"Op.2: #{sb_e['opcion_2']:02d} | Op.3: #{sb_e['opcion_3']:02d}"
    )
    return chr(10).join(out)


def generar_informe_ejecutivo_pdf(
    reporte: dict,
    df_seg: pd.DataFrame,
    ruta_pdf: Path,
    figs: dict | None = None,
) -> Path:
    """Genera el Boletín Técnico Exhaustivo en PDF (Lienzo Verde USD + 3D + 6 Expedientes Uno a Uno)."""
    ruta_pdf.parent.mkdir(parents=True, exist_ok=True)
    estandar = ejecutar_motor_estandar(reporte)
    jm = estandar["jugada_maestra"]
    esq = estandar["esquema_estandar"]

    carpeta_imgs = ruta_pdf.parent / "_tmp_pdf_charts"
    carpeta_imgs.mkdir(parents=True, exist_ok=True)
    imgs_limpiar: list[Path] = []

    # 1. Renderizar Gráfica Espacial 3D Isométrica
    ruta_3d = carpeta_imgs / "espacio_3d.png"
    construir_figura_3d_isometrica_pdf(estandar).write_image(str(ruta_3d), width=760, height=320, scale=2)
    imgs_limpiar.append(ruta_3d)

    # 2. Renderizar las 5 Micro-Gráficas Posicionales Individuales
    rutas_pos_png: dict[int, Path] = {}
    for exp in estandar["expedientes_6_posiciones"]:
        k = exp["posicion_num"]
        r_k = carpeta_imgs / f"pos_{k}.png"
        construir_micro_grafica_posicion(exp).write_image(str(r_k), width=420, height=210, scale=2)
        rutas_pos_png[k] = r_k
        imgs_limpiar.append(r_k)

    doc = SimpleDocTemplate(
        str(ruta_pdf), pagesize=letter,
        leftMargin=0.50 * inch, rightMargin=0.50 * inch,
        topMargin=0.48 * inch, bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    st_titulo = ParagraphStyle("TitExec", parent=styles["Heading1"], fontName=FONT_ITALIC, fontSize=14.2, textColor=colors.HexColor(TEXT_ESMERALDA), spaceAfter=2)
    st_titulo_oro = ParagraphStyle("TitOro", parent=styles["Heading1"], fontName=FONT_ITALIC, fontSize=14, textColor=colors.HexColor(TEXT_DORADO), spaceAfter=2)
    st_sub = ParagraphStyle("SubExec", parent=styles["Normal"], fontName=FONT_REG, fontSize=8.8, textColor=colors.HexColor("#d1fae5"), spaceAfter=3)
    st_h2 = ParagraphStyle("H2Exec", parent=styles["Heading2"], fontName=FONT_ITALIC, fontSize=10.5, textColor=colors.HexColor(TEXT_ESMERALDA), backColor=colors.HexColor(BG_USD_HEADER), borderColor=colors.HexColor("#14532d"), borderWidth=0.8, borderPadding=(4, 6, 4, 6), spaceBefore=8, spaceAfter=5)
    st_body = ParagraphStyle("BodyExec", parent=styles["Normal"], fontName=FONT_REG, fontSize=8.7, leading=12.4, textColor=colors.HexColor(TEXT_BLANCO), spaceAfter=4)
    st_eje = ParagraphStyle("EjeExec", parent=styles["Normal"], fontName=FONT_ITALIC, fontSize=8.5, leading=12.0, textColor=colors.HexColor("#e5e7eb"), backColor=colors.HexColor(BG_USD_CARD), borderColor=colors.HexColor("#134e4a"), borderWidth=0.6, borderPadding=(5, 7, 5, 7), spaceAfter=6)

    sorteo_base = int(reporte["ultimo_sorteo_base"])
    sorteo_obj = sorteo_base + 1
    dia_obj = reporte["proximo_dia_objetivo"]
    nums_u = " - ".join(f"{n:02d}" for n in jm["numeros"])

    story = []
    banner = Table(
        [
            [Paragraph(f"FICHA TÉCNICA EXHAUSTIVA Y ESPACIO 3D — SORTEO #{sorteo_obj} ({dia_obj.upper()})", st_titulo)],
            [Paragraph(f"Estándar Comercial Multi-Lotería: {esq['nombre_estandar']} | Muestra: {esq['muestra_auditada']} Sorteos | Campana Empírica: {esq['campana_suma']}", st_sub)],
        ],
        colWidths=[7.5 * inch],
    )
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(BG_USD_CARD)), ("BOX", (0, 0), (-1, -1), 1.4, colors.HexColor(BORDER_ESMERALDA)), ("PADDING", (0, 0), (-1, -1), 7)]))
    story.append(banner)

    # SECCIÓN I: ESPACIO 3D DE CONVERGENCIA
    story.append(Paragraph("I. ANÁLISIS ESPACIAL 3D: REZAGO (X) × RACHA 30S (Y) × PROBABILIDAD NEURONAL MLP (Z)", st_h2))
    story.append(Image(str(ruta_3d), width=7.4 * inch, height=3.05 * inch))
    story.append(
        Paragraph(
            "• <b>Eje X (Profundidad Horizontal):</b> Rezago o sorteos consecutivos sin salir. "
            "• <b>Eje Y (Profundidad Lateral):</b> Frecuencia en los últimos 30 sorteos. "
            "• <b>Eje Z (Altura Vertical):</b> Probabilidad asignada por la Red Neuronal MLP.<br/>"
            "• <b>Lectura Final:</b> Las 5 esferas Verde Esmeralda con líneas punteadas doradas (P1 a P5) representan los números óptimos fijados en cada posición.",
            st_eje,
        )
    )

    # SECCIÓN II: EXPEDIENTES TÉCNICOS INDIVIDUALES (POSICIÓN 1 A 5)
    story.append(Paragraph("II. EXPEDIENTE TÉCNICO INDIVIDUAL POR POSICIÓN ORDENADA (BALOTAS #1 A #5)", st_h2))

    for exp in estandar["expedientes_6_posiciones"]:
        k = exp["posicion_num"]
        ficha_izq = Paragraph(
            f"<font color='{TEXT_ESMERALDA}' size='10'><b>{exp['titulo']} — Balota Fijada: #{exp['numero_fijado']:02d}</b></font><br/>"
            f"• <b>Cuartil Histórico P25–P75:</b> {exp['rango_cuartil_p25_p75']} (Mediana: #{exp['mediana_historica']:02d})<br/>"
            f"• <b>Exactitud de Posición:</b> <b>{exp['prob_ocupar_posicion_pct']}%</b> de probabilidad de ocupar puesto #{k}<br/>"
            f"• <b>Score Posicional Final:</b> <font color='{TEXT_DORADO}'><b>{exp['score_posicional']} pts</b></font> | "
            f"<b>Reservas:</b> Op.2 <b>#{exp['opcion_2']:02d}</b> / Op.3 <b>#{exp['opcion_3']:02d}</b><br/>"
            f"• <b>Red Neuronal MLP:</b> Baloto {exp['prob_mlp_bal']}% | Revancha {exp['prob_mlp_rev']}%<br/>"
            f"• <b>Dinámica:</b> Rezago {exp['gap_prom']} sorteos | Racha 30s: {exp['racha_30']} salidas<br/>"
            f"• <b>Justificación:</b> {exp['justificacion']}",
            st_body,
        )
        img_k = Image(str(rutas_pos_png[k]), width=3.15 * inch, height=1.55 * inch)
        tarjeta = Table([[ficha_izq, img_k]], colWidths=[4.25 * inch, 3.25 * inch])
        tarjeta.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(BG_USD_CARD)),
            ("BOX", (0, 0), (-1, -1), 0.9, colors.HexColor("#14532d")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(tarjeta)
        story.append(Spacer(1, 5))
        if k == 2:
            story.append(PageBreak())

    # SECCIÓN III: EXPEDIENTE #6 (SUPERBALOTA) Y DICTAMEN FINAL UNIFICADO
    sb_e = estandar["expediente_superbalota"]
    story.append(Paragraph("III. EXPEDIENTE #6 (SUPERBALOTA 01–16) Y DICTAMEN FINAL UNIFICADO", st_h2))
    caja_sb = Table(
        [[
            Paragraph(
                f"<font color='{TEXT_DORADO}' size='10'><b>{sb_e['titulo']} — Fijada: #{sb_e['numero_fijado']:02d} ({sb_e['score_posicional']} pts)</b></font><br/>"
                f"• <b>Alternativas SB:</b> Opción 2: <b>#{sb_e['opcion_2']:02d}</b> | Opción 3: <b>#{sb_e['opcion_3']:02d}</b> | "
                f"<b>MLP SB:</b> Baloto {sb_e['prob_mlp_bal']}% / Revancha {sb_e['prob_mlp_rev']}%<br/>"
                f"• <b>Justificación Técnica:</b> {sb_e['justificacion']}",
                st_body,
            )
        ]],
        colWidths=[7.5 * inch],
    )
    caja_sb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(BG_USD_CARD)), ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor(TEXT_CELESTE)), ("PADDING", (0, 0), (-1, -1), 7)]))
    story.append(caja_sb)
    story.append(Spacer(1, 8))

    caja_final = Table(
        [
            [Paragraph(f"DICTAMEN DEFINITIVO PARA SELLAR HOY — SORTEO #{sorteo_obj} ({dia_obj.upper()})", st_titulo)],
            [Paragraph(f"COMBINACIÓN ÚNICA FIJADA:   {nums_u}   |   SUPERBALOTA: {jm['sb']:02d}", st_titulo_oro)],
            [Paragraph(f"Auditoría Estándar: Suma = {jm['suma']} (Campana {esq['campana_suma']}) • Paridad = {jm['paridad']} • Cobertura >{esq['umbral_anti_fechas']} = {jm['altos']} balotas", st_sub)],
        ],
        colWidths=[7.5 * inch],
    )
    caja_final.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(BG_USD_HEADER)), ("BOX", (0, 0), (-1, -1), 1.8, colors.HexColor(TEXT_DORADO)), ("PADDING", (0, 0), (-1, -1), 9)]))
    story.append(caja_final)

    doc.build(story, onFirstPage=_pintar_lienzo_usd, onLaterPages=_pintar_lienzo_usd)
    for p_img in imgs_limpiar:
        if p_img.exists():
            p_img.unlink()
    try:
        carpeta_imgs.rmdir()
    except OSError:
        pass
    return ruta_pdf
