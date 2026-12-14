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


def _extraer_datos_juego(data: dict) -> dict:
    ev = data.get("evaluacion_walk_forward", {})
    ventaja = float(ev.get("promedio_aciertos_top10", 0)) - float(ev.get("baseline_azar_top10", 0))
    brier = float(ev.get("brier_score", 0.11))

    # Detectar listas de balotas sin importar el nombre exacto de la clave
    listas = {k: v for k, v in data.items() if isinstance(v, list) and v and isinstance(v[0], int)}
    claves_lista = list(listas.keys())
    top_ml = data.get("top_convergencia_ml") or data.get("convergencia") or (listas[claves_lista[0]] if len(claves_lista) > 0 else [])
    racha = data.get("racha_reciente_30") or data.get("racha") or (listas[claves_lista[1]] if len(claves_lista) > 1 else [])
    rezago = data.get("presion_rezago") or data.get("rezago") or (listas[claves_lista[2]] if len(claves_lista) > 2 else [])

    # Extraer Estrategia A de forma segura
    estrategias = data.get("estrategias", {})
    jug_a = estrategias.get("A") if isinstance(estrategias, dict) else None
    if not jug_a and isinstance(estrategias, list) and estrategias:
        jug_a = estrategias[0]
    jug_a = jug_a or {}

    nums = jug_a.get("numeros") or jug_a.get("balotas") or top_ml[:5]
    sb = jug_a.get("superbalota") or jug_a.get("sb") or 1
    return {
        "brier": brier,
        "ventaja": ventaja,
        "top_ml": [int(x) for x in top_ml],
        "racha": [int(x) for x in racha],
        "rezago": [int(x) for x in rezago],
        "nums": [int(x) for x in nums],
        "sb": int(sb),
    }


def generar_ficha_html(reporte: dict) -> str:
    sorteo_obj = int(reporte["ultimo_sorteo_base"]) + 1
    dia_obj = reporte["proximo_dia_objetivo"]
    bloques = []
    for juego in ["Baloto", "Revancha"]:
        info = _extraer_datos_juego(reporte["juegos"][juego])
        estado, exp = traducir_calibracion(info["brier"], info["ventaja"])
        top_str = ", ".join(f"{n:02d}" for n in info["top_ml"]) or "Ver matriz"
        racha_str = ", ".join(f"{n:02d}" for n in info["racha"]) or "Ver matriz"
        rezago_str = ", ".join(f"{n:02d}" for n in info["rezago"]) or "Ver matriz"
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
        info = _extraer_datos_juego(reporte["juegos"][juego])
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
