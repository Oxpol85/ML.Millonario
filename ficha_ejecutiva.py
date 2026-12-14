import json
from pathlib import Path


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


def generar_ficha_html(reporte: dict) -> str:
    sorteo_obj = int(reporte["ultimo_sorteo_base"]) + 1
    dia_obj = reporte["proximo_dia_objetivo"]
    bloques = []
    for juego in ["Baloto", "Revancha"]:
        data = reporte["juegos"][juego]
        ev = data["evaluacion_walk_forward"]
        ventaja = ev["promedio_aciertos_top10"] - ev["baseline_azar_top10"]
        estado, exp = traducir_calibracion(float(ev["brier_score"]), ventaja)
        top_ml = ", ".join(f"{n:02d}" for n in data["top_convergencia_ml"])
        jug_a = data["estrategias"]["A"]
        nums_a = " - ".join(f"{n:02d}" for n in jug_a["numeros"])
        sb_a = f"{int(jug_a['superbalota']):02d}"
        suma_a = sum(jug_a["numeros"])
        pares_a = sum(1 for n in jug_a["numeros"] if n % 2 == 0)
        altos_a = sum(1 for n in jug_a["numeros"] if n > 31)
        bloques.append(
            f"<div class='conclusion-box conc-neutra' style='margin-top:8px;'>"
            f"<strong>📋 Ficha Decisión {juego} (#{sorteo_obj} {dia_obj}):</strong> {estado} — {exp}<br/>"
            f"• <strong>Núcleo ML:</strong> [{top_ml}] | "
            f"<strong>Jugada Sugerida A:</strong> <code>{nums_a}</code> + SB <strong>{sb_a}</strong> "
            f"(Suma: <strong>{suma_a}</strong> | Paridad: <strong>{pares_a}P/{5 - pares_a}I</strong> | "
            f"Altos &gt;31: <strong>{altos_a}</strong>)"
            f"</div>"
        )
    return "".join(bloques)
