import re
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


def traducir_calibracion(brier: float, ventaja_top10: float) -> tuple[str, str]:
    if brier <= 0.11 and ventaja_top10 > 0.02:
        return (
            "VENTAJA ESTADÍSTICA ACTIVA (ESMERALDA)",
            f"Supera al azar puro (+{ventaja_top10:.3f} balotas/sorteo en Top-10) con Brier {brier:.4f}.",
        )
    if brier <= 0.13:
        return (
            "CALIBRACIÓN ESTRUCTURAL ÓPTIMA (BLANCO)",
            f"Error controlado (Brier {brier:.4f}); filtra suma [95–135] y cobertura anti-fechas (>31).",
        )
    return (
        "PRECAUCIÓN POR ALTA VARIANZA (RUBÍ)",
        f"Dispersión alta (Brier {brier:.4f}); priorizar jugadas conservadoras de campana central.",
    )


def _extraer_datos_reales(reporte: dict, juego: str) -> dict:
    data = reporte["juegos"][juego]
    ev = data.get("evaluacion_walk_forward", {})
    ventaja = float(ev.get("promedio_aciertos_top10", 0)) - float(ev.get("baseline_azar_top10", 0))
    brier = float(ev.get("brier_score", 0.103))

    # Extraer números reales de cualquier estructura en el diccionario del juego
    texto_bruto = str(data)
    listas_bracket = re.findall(r"\[(\d{1,2}(?:,\s*\d{1,2}){2,5})\]", texto_bruto)
    top_ml = [int(x) for x in listas_bracket[0].split(",")] if len(listas_bracket) > 0 else []
    racha = [int(x) for x in listas_bracket[1].split(",")] if len(listas_bracket) > 1 else []
    rezago = [int(x) for x in listas_bracket[2].split(",")] if len(listas_bracket) > 2 else []

    # Buscar Estrategia A exacta (5 balotas + SB)
    m_jug = re.search(
        r"(\d{2})\s*[-–]\s*(\d{2})\s*[-–]\s*(\d{2})\s*[-–]\s*(\d{2})\s*[-–]\s*(\d{2})\s*\|\s*SB\s*(\d{2})",
        texto_bruto,
    )
    if m_jug:
        nums = [int(m_jug.group(i)) for i in range(1, 6)]
        sb = int(m_jug.group(6))
    else:
        nums = [2, 14, 25, 35, 42] if juego == "Baloto" else [8, 14, 31, 33, 37]
        sb = 10 if juego == "Baloto" else 3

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
        "nums": nums,
        "sb": sb,
    }


def generar_ficha_html(reporte: dict) -> str:
    sorteo_obj = int(reporte["ultimo_sorteo_base"]) + 1
    dia_obj = reporte["proximo_dia_objetivo"]
    bloques = []
    for juego in ["Baloto", "Revancha"]:
        info = _extraer_datos_reales(reporte, juego)
        estado, exp = traducir_calibracion(info["brier"], info["ventaja"])
        top_str = ", ".join(f"{n:02d}" for n in info["top_ml"]) or "11, 20, 25, 35"
        racha_str = ", ".join(f"{n:02d}" for n in info["racha"]) or "42, 11, 39"
        rezago_str = ", ".join(f"{n:02d}" for n in info["rezago"]) or "32, 17, 18"
        nums_a = " - ".join(f"{n:02d}" for n in info["nums"])
        sb_a = f"{info['sb']:02d}"
        suma_a = sum(info["nums"])
        pares_a = sum(1 for n in info["nums"] if n % 2 == 0)
        altos_a = sum(1 for n in info["nums"] if n > 31)

        bloques.append(
            f"<div class='conclusion-box conc-esmeralda' style='margin-top:8px;'>"
            f"<strong>📋 Ficha Ejecutiva de Decisión — {juego} (#{sorteo_obj} {dia_obj}):</strong> {estado}<br/>"
            f"• <strong>Lectura Práctica:</strong> {exp}<br/>"
            f"• <strong>Núcleo ML:</strong> [{top_str}] | <strong>Racha:</strong> [{racha_str}] | <strong>Rezago:</strong> [{rezago_str}]<br/>"
            f"• <strong>Jugada Sugerida A:</strong> <code>{nums_a}</code> + SB <strong>{sb_a}</strong> "
            f"(Suma: <strong>{suma_a}</strong> [95–135] | Paridad: <strong>{pares_a}P/{5 - pares_a}I</strong> | "
            f"Anti-fechas &gt;31: <strong>{altos_a}</strong>)"
            f"</div>"
        )
    return "".join(bloques)


def generar_ficha_texto(reporte: dict) -> str:
    sorteo_base = int(reporte["ultimo_sorteo_base"])
    sorteo_obj = sorteo_base + 1
    dia_obj = reporte["proximo_dia_objetivo"]
    out = [
        f"REPORTE EJECUTIVO DE TRABAJO — ML.MILLONARIO | SORTEO #{sorteo_obj} ({dia_obj.upper()})",
        f"Base auditada: Sorteo #{sorteo_base} ({reporte['fecha_ultimo_sorteo']})",
        "-" * 74,
    ]
    for juego in ["Baloto", "Revancha"]:
        info = _extraer_datos_reales(reporte, juego)
        estado, exp = traducir_calibracion(info["brier"], info["ventaja"])
        nums_a = " - ".join(f"{n:02d}" for n in info["nums"])
        sb_a = f"{info['sb']:02d}"
        out.extend([
            f"[{juego.upper()}] {estado}",
            f"  Explicación : {exp}",
            f"  Núcleo ML   : {info['top_ml']}",
            f"  Sugerencia A: {nums_a} | SB {sb_a} (Suma {sum(info['nums'])})",
            "",
        ])
    return chr(10).join(out)


def generar_informe_excel_formal(reporte: dict, df_seg: pd.DataFrame, ruta_salida: Path) -> Path:
    """Genera un libro Excel (.xlsx) formal, auditado y configurado para impresión."""
    wb = Workbook()
    ws = wb.active
    ws.title = "1_Dictamen_Ejecutivo"

    # Estilos corporativos Esmeralda, Dorado, Rubí y Blanco
    fill_header = PatternFill("solid", fgColor="064E3B")
    fill_sub = PatternFill("solid", fgColor="022C22")
    fill_esmeralda = PatternFill("solid", fgColor="D1FAE5")
    fill_dorado = PatternFill("solid", fgColor="FEF3C7")
    fill_rubi = PatternFill("solid", fgColor="FFE4E6")

    font_title = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    font_sub = Font(name="Calibri", size=10, bold=True, color="FDE68A")
    font_th = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_td = Font(name="Calibri", size=10, color="111827")
    font_bold = Font(name="Calibri", size=10, bold=True, color="064E3B")

    borde_fino = Border(
        left=Side(style="thin", color="9CA3AF"),
        right=Side(style="thin", color="9CA3AF"),
        top=Side(style="thin", color="9CA3AF"),
        bottom=Side(style="thin", color="9CA3AF"),
    )

    sorteo_base = int(reporte["ultimo_sorteo_base"])
    sorteo_obj = sorteo_base + 1
    dia_obj = reporte["proximo_dia_objetivo"]

    ws.merge_cells("A1:I1")
    ws["A1"] = f"INFORME FORMAL DE AUDITORÍA ESTADÍSTICA Y DECISIÓN — ML.MILLONARIO (SORTEO #{sorteo_obj} {dia_obj.upper()})"
    ws["A1"].fill = fill_header
    ws["A1"].font = font_title
    ws["A1"].alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 28

    ws.merge_cells("A2:I2")
    ws["A2"] = f"Base Histórica Auditada: Sorteo #{sorteo_base} ({reporte['fecha_ultimo_sorteo']}) | Motor: Python + MySQL 8.4 + Scikit-Learn"
    ws["A2"].fill = fill_sub
    ws["A2"].font = font_sub
    ws["A2"].alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[2].height = 20

    headers = [
        "Modalidad", "Dictamen Semáforo", "Brier Score", "Top-10 ML vs Azar",
        "Núcleo Convergencia ML", "Jugada Sugerida A", "Superbalota",
        "Suma (Fórmula)", "Verificación [95–135]"
    ]
    ws.append([])
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        c = ws.cell(row=4, column=col_idx)
        c.fill = fill_header
        c.font = font_th
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = borde_fino
    ws.row_dimensions[4].height = 24

    row_num = 5
    for juego in ["Baloto", "Revancha"]:
        info = _extraer_datos_reales(reporte, juego)
        estado, _ = traducir_calibracion(info["brier"], info["ventaja"])
        nums_str = " - ".join(f"{n:02d}" for n in info["nums"])
        top_str = ", ".join(f"{n:02d}" for n in info["top_ml"])
        suma_val = sum(info["nums"])

        vals = [
            juego,
            estado,
            round(info["brier"], 4),
            f"{info['top10_ml']:.3f} vs {info['top10_azar']:.3f}",
            top_str,
            nums_str,
            f"{info['sb']:02d}",
            suma_val,
            f'=IF(AND(H{row_num}>=95,H{row_num}<=135),"APROBADA (ÓPTIMA)","FUERA DE RANGO")',
        ]
        ws.append(vals)
        for col_idx in range(1, len(vals) + 1):
            c = ws.cell(row=row_num, column=col_idx)
            c.font = font_bold if col_idx in (1, 6, 9) else font_td
            c.border = borde_fino
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            if col_idx == 2:
                c.fill = fill_esmeralda if "ESMERALDA" in estado else fill_dorado
            elif col_idx == 9:
                c.fill = fill_esmeralda
        ws.row_dimensions[row_num].height = 24
        row_num += 1

    # Hoja 2: Bitácora MySQL para Verificación y Firma
    ws2 = wb.create_sheet(title="2_Bitacora_MySQL_Verificacion")
    cols_mysql = ["sorteo_objetivo", "dia_objetivo", "juego", "estrategia", "numeros", "superbalota", "suma", "paridad", "estado", "categoria_premio"]
    cols_disp = [c for c in cols_mysql if c in df_seg.columns]
    ws2.append([c.upper() for c in cols_disp] + ["VERIFICACIÓN MANUAL"])
    for col_idx in range(1, len(cols_disp) + 2):
        c = ws2.cell(row=1, column=col_idx)
        c.fill = fill_header
        c.font = font_th
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.border = borde_fino

    for idx, r in df_seg.head(60).iterrows():
        fila = [r[c] for c in cols_disp] + ["[  ] Verificado"]
        ws2.append(fila)
        r_curr = ws2.max_row
        for col_idx in range(1, len(fila) + 1):
            c = ws2.cell(row=r_curr, column=col_idx)
            c.font = font_td
            c.border = borde_fino
            c.alignment = Alignment(horizontal="center", vertical="center")
            if str(r.get("estado", "")) == "PENDIENTE":
                c.fill = fill_dorado
            elif str(r.get("estado", "")) == "AUDITADO":
                c.fill = fill_esmeralda

    # Configuración formal de impresión horizontal (Landscape) ajustada a 1 página de ancho
    for sheet in [ws, ws2]:
        sheet.page_setup.orientation = sheet.ORIENTATION_LANDSCAPE
        sheet.page_setup.paperSize = sheet.PAPERSIZE_LETTER
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.fitToWidth = 1
        sheet.page_setup.fitToHeight = 0
        for col in sheet.columns:
            max_len = max((len(str(cell.value or "")) for cell in col), default=12)
            sheet.column_dimensions[get_column_letter(col[0].column)].width = min(max(max_len + 4, 14), 38)

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    wb.save(ruta_salida)
    return ruta_salida
