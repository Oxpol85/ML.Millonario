"""Fuente única de tarifas, categorías de premio y EV teórico de Baloto y Revancha (2026)."""
from __future__ import annotations

import math

# Tarifas oficiales vigentes desde el 1 de junio de 2025 (IVA incluido)
COSTO_JUEGO_COP: dict[str, int] = {"Baloto": 6000, "Revancha": 3000}

# Acumulados iniciales oficiales desde el 1 de junio de 2025
ACUMULADO_INICIAL_COP: dict[str, int] = {
    "Baloto": 4_300_000_000,
    "Revancha": 2_000_000_000,
}

# Premios secundarios de referencia por categoría (aciertos_bolas, acerto_sb).
# Al ser bolsa parimutuel, los valores reales varían en cada sorteo según ventas y ganadores.
PREMIOS_REF_COP: dict[str, dict[tuple[int, bool], int]] = {
    "Baloto": {
        (5, True): 4_300_000_000,
        (5, False): 33_886_364,
        (4, True): 2_063_667,
        (4, False): 137_752,
        (3, True): 47_547,
        (3, False): 10_397,
        (2, True): 10_337,
        (1, True): 6_000,
        (0, True): 6_000,
    },
    "Revancha": {
        (5, True): 2_000_000_000,
        (5, False): 10_900_000,
        (4, True): 746_941,
        (4, False): 58_530,
        (3, True): 20_403,
        (3, False): 4_450,
        (2, True): 4_416,
        (1, True): 3_000,
        (0, True): 3_000,
    },
}

TOTAL_COMB_BOLAS: int = math.comb(43, 5)
TOTAL_COMBINACIONES: int = TOTAL_COMB_BOLAS * 16


def clasificar_premio(
    aciertos_bolas: int,
    acerto_sb: bool,
    juego: str = "Baloto",
    acumulado_cop: int | None = None,
) -> tuple[str, int, int]:
    """Retorna (etiqueta, nivel, premio_cop) incluyendo 0+SB y 1+SB."""
    clave_juego = "Revancha" if str(juego).strip().lower() == "revancha" else "Baloto"
    tabla = PREMIOS_REF_COP[clave_juego]
    reintegro = COSTO_JUEGO_COP[clave_juego]
    key = (int(aciertos_bolas), bool(acerto_sb))

    if key == (5, True):
        monto = int(acumulado_cop) if acumulado_cop is not None else tabla[key]
        return "5 + SB (Gran Acumulado)", 8, monto
    if key == (5, False):
        return "5 Balotas (2do Premio)", 7, tabla[key]
    if key == (4, True):
        return "4 + SB (3er Premio)", 6, tabla[key]
    if key == (4, False):
        return "4 Balotas (4to Premio)", 5, tabla[key]
    if key == (3, True):
        return "3 + SB (5to Premio)", 4, tabla[key]
    if key == (3, False):
        return "3 Balotas (6to Premio)", 3, tabla[key]
    if key == (2, True):
        return "2 + SB (7mo Premio)", 2, tabla[key]
    if key == (1, True):
        return "1 + SB (Reintegro)", 1, reintegro
    if key == (0, True):
        return "0 + SB (Reintegro)", 1, reintegro
    return f"Sin premio ({aciertos_bolas}B{' + SB' if acerto_sb else ''})", 0, 0


def esperado_azar_por_boleto(
    juego: str = "Baloto",
    incluir_premio_mayor: bool = False,
    acumulado_cop: int | None = None,
) -> dict[str, float]:
    """Calcula la probabilidad exacta de premio y el pago esperado por boleto al azar."""
    clave_juego = "Revancha" if str(juego).strip().lower() == "revancha" else "Baloto"
    costo = float(COSTO_JUEGO_COP[clave_juego])
    ev_cop = 0.0
    p_hit_pago = 0.0

    for b in range(6):
        comb_b = math.comb(5, b) * math.comb(38, 5 - b)
        for sb in (False, True):
            prob = (comb_b * (1 if sb else 15)) / float(TOTAL_COMBINACIONES)
            _, nivel, premio = clasificar_premio(b, sb, clave_juego, acumulado_cop)
            if nivel > 0:
                p_hit_pago += prob
                if incluir_premio_mayor or nivel < 8:
                    ev_cop += prob * premio

    return {
        "costo_cop": costo,
        "ev_esperado_cop": round(ev_cop, 2),
        "roi_esperado_pct": round(((ev_cop - costo) / costo) * 100.0, 2),
        "tasa_hits_pagos_pct": round(p_hit_pago * 100.0, 3),
    }
