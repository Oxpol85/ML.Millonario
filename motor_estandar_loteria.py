import json
import re
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd


def detectar_esquema_loteria(df: pd.DataFrame, nombre_archivo: str = "Baloto & Revancha") -> dict:
    """Auto-detecta parámetros universales de cualquier CSV de lotería (Baloto, Powerball, Melate, etc.)."""
    num_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not any(k in c.lower() for k in ("sorteo", "pos", "ano", "year", "mes", "dia"))
    ]
    bal_all = [c for c in num_cols if "sb" not in c.lower() and 1 <= df[c].min() and 18 <= df[c].max() <= 99]
    sb_all = [c for c in num_cols if ("sb" in c.lower() or (1 <= df[c].min() and 5 <= df[c].max() <= 17)) and c not in bal_all]

    bal_cols = [c for c in bal_all if not re.search(r"(^r\d|rev)", c.lower())][:5]
    if len(bal_cols) < 5:
        bal_cols = bal_all[:5]

    max_balota = int(max(df[c].max() for c in bal_cols))
    max_sb = int(df[sb_all[0]].max()) if sb_all else 16

    # Calcular campana empírica real (percentiles P16 a P84 = 68% central)
    sumas_hist = df[bal_cols].dropna().sum(axis=1)
    p16_suma = int(round(np.percentile(sumas_hist, 16)))
    p84_suma = int(round(np.percentile(sumas_hist, 84)))
    mediana_suma = int(round(np.median(sumas_hist)))

    return {
        "nombre_estandar": nombre_archivo,
        "num_balotas": len(bal_cols),
        "rango_balota": [1, max_balota],
        "rango_sb": [1, max_sb],
        "campana_suma": [p16_suma, p84_suma],
        "mediana_suma": mediana_suma,
        "umbral_anti_fechas": 31 if max_balota > 31 else int(max_balota * 0.7),
        "muestra_auditada": int(len(df)),
    }


def _calcular_estadisticas_orden_posicional(
    df: pd.DataFrame,
    cols_bal: list[str],
    max_balota: int,
) -> dict[int, dict]:
    """Calcula la distribución exacta de cada posición ordenada X(1) < X(2) < X(3) < X(4) < X(5)."""
    mat = np.sort(df[cols_bal].dropna().to_numpy(dtype=int), axis=1)
    # Ponderar más los últimos 150 sorteos para capturar régimen vigente sin perder base histórica
    mat_reciente = mat[-150:] if len(mat) > 150 else mat
    stats_pos: dict[int, dict] = {}

    for pos_idx in range(mat.shape[1]):
        col_full = mat[:, pos_idx]
        col_rec = mat_reciente[:, pos_idx]
        p10, p25, p50, p75, p90 = np.percentile(col_full, [10, 25, 50, 75, 90])

        # Probabilidad empírica suavizada de que el número b ocupe exactamente la posición pos_idx + 1
        conteos_full = np.bincount(col_full, minlength=max_balota + 1)[1:] / float(len(col_full))
        conteos_rec = np.bincount(col_rec, minlength=max_balota + 1)[1:] / float(len(col_rec))
        prob_suavizada = 0.55 * conteos_full + 0.45 * conteos_rec
        max_p = float(prob_suavizada.max()) if prob_suavizada.max() > 0 else 1.0

        probs_dict = {
            b: round(float(prob_suavizada[b - 1]) * 100, 2)
            for b in range(1, max_balota + 1)
        }
        afinidad_norm = {
            b: round(float(prob_suavizada[b - 1]) / max_p, 4)
            for b in range(1, max_balota + 1)
        }

        stats_pos[pos_idx + 1] = {
            "posicion": pos_idx + 1,
            "p10": int(round(p10)),
            "p25": int(round(p25)),
            "mediana": int(round(p50)),
            "p75": int(round(p75)),
            "p90": int(round(p90)),
            "media": round(float(np.mean(col_full)), 2),
            "std": round(float(np.std(col_full)), 2),
            "prob_posicion_pct": probs_dict,
            "afinidad_normalizada": afinidad_norm,
        }
    return stats_pos


def _buscar_lista_recursiva(nodo, claves: tuple[str, ...]) -> list[int]:
    if isinstance(nodo, dict):
        for k, v in nodo.items():
            if any(c in str(k).lower() for c in claves) and isinstance(v, list) and v:
                if all(isinstance(x, (int, float, np.integer)) for x in v):
                    return [int(x) for x in v]
            res = _buscar_lista_recursiva(v, claves)
            if res:
                return res
    elif isinstance(nodo, list):
        for item in nodo:
            res = _buscar_lista_recursiva(item, claves)
            if res:
                return res
    return []


def _evaluar_modalidad_independiente(
    nombre_juego: str,
    df: pd.DataFrame,
    cols_juego: list[str],
    col_sb: str | None,
    j_rep: dict,
    j_mlp: dict,
    esquema: dict,
    dia_objetivo: str,
) -> dict:
    """Evalúa UNA modalidad con el 100% de su propio historial (cero mezcla cruzada)."""
    max_b = esquema["rango_balota"][1]
    max_sb = esquema["rango_sb"][1]
    umbral_altos = esquema["umbral_anti_fechas"]

    df_j = df.dropna(subset=cols_juego).copy()
    mat_j_ord = np.sort(df_j[cols_juego].to_numpy(dtype=int), axis=1)
    mat_j = [set(r) for r in mat_j_ord]
    n_hist = len(mat_j)
    esperado_pct = round(100.0 * 5.0 / max_b, 2)

    pos_j = _calcular_estadisticas_orden_posicional(df_j, cols_juego, max_b)

    ens_j = _buscar_lista_recursiva(j_rep, ("ensamble", "convergencia", "top6", "top_6"))
    cal_j = _buscar_lista_recursiva(j_rep, ("caliente", "racha", "momentum"))
    rez_j = _buscar_lista_recursiva(j_rep, ("rezag", "atras", "gap"))
    afi_j = _buscar_lista_recursiva(j_rep, ("afinidad", "dia_objetivo"))
    sb_top_j = _buscar_lista_recursiva(j_rep, ("top3_superbalotas", "sb_top", "superbalota_top", "top_sb")) or []

    puntaje_global: dict[int, float] = {}
    desglose_vectores: dict[int, dict] = {}
    universo_3d: list[dict] = []

    for b in range(1, max_b + 1):
        frec_abs = sum(1 for s in mat_j if b in s)
        frec_pct = round(100.0 * frec_abs / n_hist, 2) if n_hist else 0.0
        racha_30 = sum(1 for s in mat_j[-30:] if b in s)
        gap_j = next((bk - 1 for bk in range(1, min(n_hist, 60) + 1) if b in mat_j[-bk]), 60)
        p_mlp = float(j_mlp.get("probabilidades_balotas_pct", {}).get(str(b), esperado_pct))

        sc_ens = 0.0
        razones = []
        if b in ens_j:
            idx_e = ens_j.index(b)
            pts = max(10.0, 44.0 - idx_e * 4.5)
            sc_ens += pts
            razones.append(f"Ensamble {nombre_juego} #{idx_e+1} (+{pts:.0f})")

        sc_mlp = round(p_mlp * 2.1, 1)
        if b in j_mlp.get("top10_prediccion", [])[:6]:
            razones.append(f"Top Neuronal MLP {nombre_juego} ({p_mlp:.2f}%)")

        sc_rr = 0.0
        if b in cal_j[:4]:
            sc_rr += 14.0
            razones.append("Racha Caliente 30s (+14)")
        if b in rez_j[:3]:
            sc_rr += 10.0
            razones.append("Presión Rezago (+10)")

        sc_afi = 0.0
        if b in afi_j:
            sc_afi += 16.0
            razones.append(f"Afinidad {dia_objetivo} (+16)")

        total_b = round(sc_ens + sc_mlp + sc_rr + sc_afi, 1)
        puntaje_global[b] = total_b

        mejor_pos = max(range(1, 6), key=lambda k: pos_j[k]["afinidad_normalizada"][b])

        desglose_vectores[b] = {
            "numero": b,
            "score_base": total_b,
            "vectores": {"mlp": sc_mlp, "ensamble": sc_ens, "racha_rezago": sc_rr, "afinidad": sc_afi},
            "prob_mlp_pct": round(p_mlp, 2),
            "frec_hist_abs": frec_abs,
            "frec_hist_pct": frec_pct,
            "esperado_pct": esperado_pct,
            "racha_30": racha_30,
            "gap_actual": gap_j,
            "posicion_natural": mejor_pos,
            "razones": razones or ["Equilibrio estructural campana"],
        }

        universo_3d.append({
            "juego": nombre_juego,
            "balota": b,
            "etiqueta": f"#{b:02d}",
            "x_rezago": gap_j,
            "y_racha30": racha_30,
            "z_prob_mlp": round(p_mlp, 2),
            "frec_hist_abs": frec_abs,
            "frec_hist_pct": frec_pct,
            "esperado_pct": esperado_pct,
            "score_total": total_b,
            "posicion_natural": mejor_pos,
            "zona": "Alta (>31 Anti-Fechas)" if b > umbral_altos else "Central/Baja (01-31)",
        })

    # Candidatos por posición ordenada k = 1..5 usando únicamente este juego
    candidatos_por_pos: dict[int, list[dict]] = {}
    for k in range(1, 6):
        p_info = pos_j[k]
        p10_k = float(np.percentile(mat_j_ord[:, k - 1], 10))
        p90_k = float(np.percentile(mat_j_ord[:, k - 1], 90))
        lista_k = []
        lista_k_respaldo = []
        lista_todos = []
        for b in range(1, max_b + 1):
            afi_pos = p_info["afinidad_normalizada"][b]
            prob_pos_pct = round(p_info["prob_posicion_pct"][b], 2)
            # Pondera puntaje global vs afinidad posicional dentro del mismo juego (no mezcla juegos)
            score_posicional = round(puntaje_global[b] * (0.30 + 0.70 * afi_pos), 1)
            dv = desglose_vectores[b]
            item = {
                "numero": b,
                "score_posicional": score_posicional,
                "score_base": dv["score_base"],
                "prob_ocupar_posicion_pct": prob_pos_pct,
                "afinidad_posicional": round(afi_pos * 100, 1),
                "prob_mlp_pct": dv["prob_mlp_pct"],
                "prob_mlp_bal": dv["prob_mlp_pct"] if nombre_juego == "Baloto" else None,
                "prob_mlp_rev": dv["prob_mlp_pct"] if nombre_juego == "Revancha" else None,
                "frec_hist_pct": dv["frec_hist_pct"],
                "gap_prom": dv["gap_actual"],
                "racha_30": dv["racha_30"],
                "vectores": dv["vectores"],
                "justificacion": " | ".join(dv["razones"][:3]),
            }
            lista_todos.append(item)
            if afi_pos >= 0.08:
                lista_k_respaldo.append(item)
            if p10_k <= b <= p90_k and afi_pos >= 0.25:
                lista_k.append(item)
        if len(lista_k) < 4:
            lista_k = lista_k_respaldo or lista_todos
        lista_k.sort(key=lambda it: it["score_posicional"], reverse=True)
        candidatos_por_pos[k] = lista_k[:6]

    # Suma y filtros estructurales propios del juego
    sumas_j = mat_j_ord.sum(axis=1)
    s_min, s_max = esquema["campana_suma"]
    s_centro = int(round(float(np.median(sumas_j))))
    s_p10 = int(round(float(np.percentile(sumas_j, 10))))
    s_p90 = int(round(float(np.percentile(sumas_j, 90))))

    mejor_tupla = None
    mejor_valor = -1.0
    pools = [[c["numero"] for c in candidatos_por_pos[k][:5]] for k in range(1, 6)]
    for b1 in pools[0]:
        for b2 in pools[1]:
            if b2 <= b1:
                continue
            for b3 in pools[2]:
                if b3 <= b2:
                    continue
                for b4 in pools[3]:
                    if b4 <= b3:
                        continue
                    for b5 in pools[4]:
                        if b5 <= b4:
                            continue
                        combo = [b1, b2, b3, b4, b5]
                        suma = sum(combo)
                        pares = sum(1 for x in combo if x % 2 == 0)
                        altos = sum(1 for x in combo if x > umbral_altos)
                        if s_min <= suma <= s_max and pares in (2, 3) and altos >= 2:
                            sc_pos = sum(
                                next(c["score_posicional"] for c in candidatos_por_pos[i + 1] if c["numero"] == val)
                                for i, val in enumerate(combo)
                            )
                            sc_total = sc_pos - abs(suma - s_centro) * 0.35
                            if sc_total > mejor_valor:
                                mejor_valor = sc_total
                                mejor_tupla = combo

    if not mejor_tupla:
        mejor_tupla = sorted([candidatos_por_pos[k][0]["numero"] for k in range(1, 6)])

    expedientes_posiciones = []
    for i, num_elegido in enumerate(mejor_tupla):
        k = i + 1
        cands_k = candidatos_por_pos[k]
        titular = next((c for c in cands_k if c["numero"] == num_elegido), cands_k[0])
        alternativas = [c for c in cands_k if c["numero"] != num_elegido][:2]
        op2 = alternativas[0]["numero"] if len(alternativas) > 0 else num_elegido
        op3 = alternativas[1]["numero"] if len(alternativas) > 1 else num_elegido
        p_info = pos_j[k]
        rango_q = f"[{p_info['p25']:02d} – {p_info['p75']:02d}]"
        mediana_k = int(round(p_info["mediana"]))

        expedientes_posiciones.append({
            "posicion_num": k,
            "titulo": f"Posición #{k} (Ordenada)",
            "rango_cuartil_p25_p75": rango_q,
            "mediana_historica": mediana_k,
            "numero_fijado": num_elegido,
            "opcion_2": op2,
            "opcion_3": op3,
            "score_posicional": titular["score_posicional"],
            "prob_ocupar_posicion_pct": titular["prob_ocupar_posicion_pct"],
            "prob_mlp_pct": titular["prob_mlp_pct"],
            "prob_mlp_bal": titular["prob_mlp_bal"],
            "prob_mlp_rev": titular["prob_mlp_rev"],
            "frec_hist_pct": titular["frec_hist_pct"],
            "gap_prom": titular["gap_prom"],
            "racha_30": titular["racha_30"],
            "vectores": titular["vectores"],
            "justificacion": titular["justificacion"],
            "top5_candidatos_posicion": cands_k[:5],
        })

    # Expediente #6: Superbalota (01..16) 100% de esta modalidad
    sb_hist = df[col_sb].dropna().to_numpy(dtype=int) if col_sb and col_sb in df.columns else np.array([], dtype=int)
    n_sb = len(sb_hist)
    sb_esperado_pct = round(100.0 / max_sb, 2)

    cands_sb = []
    for sb in range(1, max_sb + 1):
        sc_sb = 0.0
        raz_sb = []
        if sb in sb_top_j:
            idx_s = sb_top_j.index(sb)
            pts = 45.0 - idx_s * 10.0
            sc_sb += pts
            raz_sb.append(f"Ensamble SB {nombre_juego} #{idx_s+1} (+{pts:.0f})")

        p_sb = float(j_mlp.get("probabilidades_sb_pct", {}).get(str(sb), sb_esperado_pct))
        sc_mlp_sb = round(p_sb * 3.2, 1)
        sc_sb += sc_mlp_sb
        if sb in j_mlp.get("sb_top4_prediccion", [])[:3]:
            raz_sb.append(f"MLP SB {nombre_juego} ({p_sb:.2f}%)")

        frec_sb_abs = int(np.sum(sb_hist == sb)) if n_sb else 0
        frec_sb_pct = round(100.0 * frec_sb_abs / n_sb, 2) if n_sb else sb_esperado_pct
        gap_sb = next((bk - 1 for bk in range(1, min(n_sb, 60) + 1) if sb_hist[-bk] == sb), 60) if n_sb else None

        cands_sb.append({
            "numero": sb,
            "score_posicional": round(sc_sb, 1),
            "prob_mlp_pct": round(p_sb, 2),
            "prob_mlp_bal": round(p_sb, 2) if nombre_juego == "Baloto" else None,
            "prob_mlp_rev": round(p_sb, 2) if nombre_juego == "Revancha" else None,
            "frec_hist_abs": frec_sb_abs,
            "frec_hist_pct": frec_sb_pct,
            "esperado_pct": sb_esperado_pct,
            "gap_actual": gap_sb,
            "justificacion": " | ".join(raz_sb) or "Distribución uniforme SB",
        })

    cands_sb.sort(key=lambda x: x["score_posicional"], reverse=True)
    sb_titular = cands_sb[0]

    return {
        "juego": nombre_juego,
        "peso_propio": 1.0,
        "n_sorteos_historico": n_hist,
        "estadistica_suma": {
            "mediana_historica": s_centro,
            "p10": s_p10,
            "p90": s_p90,
            "campana_filtro": [s_min, s_max],
        },
        "jugada_maestra": {
            "numeros": mejor_tupla,
            "sb": sb_titular["numero"],
            "sb_alt1": cands_sb[1]["numero"],
            "sb_alt2": cands_sb[2]["numero"],
            "sb_score": sb_titular["score_posicional"],
            "sb_justificacion": sb_titular["justificacion"],
            "suma": sum(mejor_tupla),
            "paridad": f"{sum(1 for x in mejor_tupla if x % 2 == 0)}P/{sum(1 for x in mejor_tupla if x % 2 != 0)}I",
            "altos": sum(1 for x in mejor_tupla if x > umbral_altos),
        },
        "expedientes_6_posiciones": expedientes_posiciones,
        "expediente_superbalota": {
            "titulo": f"Posición #6 — Superbalota {nombre_juego} (01–{max_sb:02d})",
            "numero_fijado": sb_titular["numero"],
            "opcion_2": cands_sb[1]["numero"],
            "opcion_3": cands_sb[2]["numero"],
            "score_posicional": sb_titular["score_posicional"],
            "prob_mlp_pct": sb_titular["prob_mlp_pct"],
            "prob_mlp_bal": sb_titular["prob_mlp_bal"],
            "prob_mlp_rev": sb_titular["prob_mlp_rev"],
            "justificacion": sb_titular["justificacion"],
            "top5_candidatos_sb": cands_sb[:5],
        },
        "universo_3d": universo_3d,
    }


def ejecutar_motor_estandar(reporte_ml: dict | None = None) -> dict:
    """Ejecuta el estándar comercial en modo independiente 100% Baloto / 100% Revancha."""
    if reporte_ml is None:
        reporte_ml = json.loads(Path("reports/diagnostico_ml.json").read_text(encoding="utf-8"))

    ruta_mlp = Path("docs/diagnostico_mlp.json")
    if not ruta_mlp.exists():
        from red_neuronal_mlp import ejecutar_auditoria_mlp
        diag_mlp = ejecutar_auditoria_mlp()
    else:
        diag_mlp = json.loads(ruta_mlp.read_text(encoding="utf-8"))

    df = pd.read_csv("data/historico_baloto.csv", sep=None, engine="python")
    cols_s = [c for c in df.columns if "sorteo" in c.lower() and pd.api.types.is_numeric_dtype(df[c])]
    if cols_s:
        df = df.sort_values(cols_s[0], ascending=True).reset_index(drop=True)

    esquema = detectar_esquema_loteria(df, "Baloto & Revancha Colombia (100% / 100% Independiente)")
    max_b = esquema["rango_balota"][1]

    # Detección explícita de columnas por juego (fallback por regex si cambiara el CSV)
    if all(f"Baloto_{i}" in df.columns for i in range(1, 6)):
        cols_bal = [f"Baloto_{i}" for i in range(1, 6)]
    else:
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not any(k in c.lower() for k in ("sorteo", "pos", "ano", "year", "mes", "dia"))]
        bal_all = [c for c in num_cols if "sb" not in c.lower() and 1 <= df[c].min() and 18 <= df[c].max() <= 99]
        cols_bal = [c for c in bal_all if not re.search(r"(^r\d|rev)", c.lower())][:5] or bal_all[:5]

    if all(f"Revancha_{i}" in df.columns for i in range(1, 6)):
        cols_rev = [f"Revancha_{i}" for i in range(1, 6)]
    else:
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not any(k in c.lower() for k in ("sorteo", "pos", "ano", "year", "mes", "dia"))]
        bal_all = [c for c in num_cols if "sb" not in c.lower() and 1 <= df[c].min() and 18 <= df[c].max() <= 99]
        cols_rev = [c for c in bal_all if re.search(r"(^r\d|rev)", c.lower())][:5] or (bal_all[5:10] if len(bal_all) >= 10 else cols_bal)

    col_sb_bal = "Baloto_SB" if "Baloto_SB" in df.columns else next((c for c in df.columns if "sb" in c.lower() and "rev" not in c.lower()), None)
    col_sb_rev = "Revancha_SB" if "Revancha_SB" in df.columns else next((c for c in df.columns if "sb" in c.lower() and "rev" in c.lower()), None)

    dia_obj = reporte_ml.get("proximo_dia_objetivo", "Próximo sorteo")

    res_bal = _evaluar_modalidad_independiente(
        "Baloto", df, cols_bal, col_sb_bal,
        reporte_ml["juegos"]["Baloto"], diag_mlp["juegos"]["Baloto"],
        esquema, dia_obj,
    )
    res_rev = _evaluar_modalidad_independiente(
        "Revancha", df, cols_rev, col_sb_rev,
        reporte_ml["juegos"]["Revancha"], diag_mlp["juegos"]["Revancha"],
        esquema, dia_obj,
    )

    # Cruce puramente informativo (NO genera una tercera jugada)
    set_b = set(res_bal["jugada_maestra"]["numeros"])
    set_r = set(res_rev["jugada_maestra"]["numeros"])
    top10_b = {x["balota"] for x in sorted(res_bal["universo_3d"], key=lambda it: it["score_total"], reverse=True)[:10]}
    top10_r = {x["balota"] for x in sorted(res_rev["universo_3d"], key=lambda it: it["score_total"], reverse=True)[:10]}

    coincidencias = {
        "balotas_baloto": res_bal["jugada_maestra"]["numeros"],
        "balotas_revancha": res_rev["jugada_maestra"]["numeros"],
        "balotas_en_comun": sorted(set_b & set_r),
        "cantidad_en_comun": len(set_b & set_r),
        "sb_baloto": res_bal["jugada_maestra"]["sb"],
        "sb_revancha": res_rev["jugada_maestra"]["sb"],
        "sb_coincide": res_bal["jugada_maestra"]["sb"] == res_rev["jugada_maestra"]["sb"],
        "top10_en_comun": sorted(top10_b & top10_r),
        "solapamiento_esperado_azar": round(25.0 / max_b, 3),
        "nota": "Comparativa informativa entre dos ejecuciones 100% independientes. No constituye una tercera jugada.",
    }

    from datetime import datetime as _dt
    resultado = {
        "fecha_ejecucion": _dt.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ultimo_sorteo_base": diag_mlp.get("ultimo_sorteo_base"),
        "ultima_fecha_base": diag_mlp.get("ultima_fecha_base"),
        "pesos_modalidad": {"modo": "100/100_independiente", "Baloto": 1.0, "Revancha": 1.0},
        "esquema_estandar": esquema,
        "juegos": {
            "Baloto": res_bal,
            "Revancha": res_rev,
        },
        "coincidencias": coincidencias,
        # Alias temporales de compatibilidad (archivar_historico.py) -> espejo puro de Baloto 100%
        "modo_compat_raiz": "Baloto_100_puro",
        "jugada_maestra": res_bal["jugada_maestra"],
        "expedientes_6_posiciones": res_bal["expedientes_6_posiciones"],
        "expediente_superbalota": res_bal["expediente_superbalota"],
        "universo_3d": res_bal["universo_3d"],
    }

    out_path = Path("docs/diagnostico_estandar.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    return resultado


if __name__ == "__main__":
    res = ejecutar_motor_estandar()
    print("=" * 84)
    print("MOTOR ESTANDAR INDEPENDIENTE (100% BALOTO / 100% REVANCHA — SIN MEZCLA 70/30)")
    print("=" * 84)
    for nombre in ("Baloto", "Revancha"):
        rj = res["juegos"][nombre]
        jm = rj["jugada_maestra"]
        print(f"\n>>> [{nombre.upper()} 100%] Base: {rj['n_sorteos_historico']} sorteos | Jugada: {jm['numeros']} | SB: {jm['sb']:02d} (Suma {jm['suma']}, {jm['paridad']}, >31: {jm['altos']})")
        for exp in rj["expedientes_6_posiciones"]:
            print(
                f"  {exp['titulo']} | Rango P25-P75: {exp['rango_cuartil_p25_p75']} | "
                f"Fijada: #{exp['numero_fijado']:02d} ({exp['score_posicional']} pts, Prob Pos: {exp['prob_ocupar_posicion_pct']}%) | "
                f"Op.2: #{exp['opcion_2']:02d} | Op.3: #{exp['opcion_3']:02d}"
            )
        sb_e = rj["expediente_superbalota"]
        print(
            f"  {sb_e['titulo']} | Fijada: #{sb_e['numero_fijado']:02d} ({sb_e['score_posicional']} pts) | "
            f"Op.2: #{sb_e['opcion_2']:02d} | Op.3: #{sb_e['opcion_3']:02d}"
        )
    c = res["coincidencias"]
    print(f"\n>>> COINCIDENCIAS INFORMATIVAS (NO ES 3RA JUGADA): balotas={c['balotas_en_comun']} ({c['cantidad_en_comun']}/5 vs azar {c['solapamiento_esperado_azar']}) | SB coincide={c['sb_coincide']} | Top-10 común={c['top10_en_comun']}")
