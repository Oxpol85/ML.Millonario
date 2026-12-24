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


def ejecutar_motor_estandar(reporte_ml: dict | None = None) -> dict:
    """Ejecuta el estándar comercial completo: esquema + orden posicional + MLP + espacio 3D."""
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

    esquema = detectar_esquema_loteria(df, "Baloto & Revancha Colombia (Estándar Multi-Lotería)")
    max_b = esquema["rango_balota"][1]
    max_sb = esquema["rango_sb"][1]

    num_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not any(k in c.lower() for k in ("sorteo", "pos", "ano", "year", "mes", "dia"))
    ]
    bal_all = [c for c in num_cols if "sb" not in c.lower() and 1 <= df[c].min() and 18 <= df[c].max() <= 99]
    cols_bal = [c for c in bal_all if not re.search(r"(^r\d|rev)", c.lower())][:5] or bal_all[:5]
    cols_rev = [c for c in bal_all if re.search(r"(^r\d|rev)", c.lower())][:5] or (bal_all[5:10] if len(bal_all) >= 10 else cols_bal)

    # Combinar matrices de orden posicional de ambas modalidades para el dictamen unificado
    pos_bal = _calcular_estadisticas_orden_posicional(df, cols_bal, max_b)
    pos_rev = _calcular_estadisticas_orden_posicional(df, cols_rev, max_b)

    # Métricas directas por balota (Racha 30s, Rezago Gap, Frecuencia 15s) desde el histórico real
    mat_b = [set(r) for r in df[cols_bal].dropna().to_numpy(dtype=int)]
    mat_r = [set(r) for r in df[cols_rev].dropna().to_numpy(dtype=int)]
    n_hist = len(mat_b)

    b_rep = reporte_ml["juegos"]["Baloto"]
    r_rep = reporte_ml["juegos"]["Revancha"]
    b_mlp = diag_mlp["juegos"]["Baloto"]
    r_mlp = diag_mlp["juegos"]["Revancha"]

    ens_b = _buscar_lista_recursiva(b_rep, ("ensamble", "convergencia", "top6", "top_6"))
    ens_r = _buscar_lista_recursiva(r_rep, ("ensamble", "convergencia", "top6", "top_6"))
    cal_b = _buscar_lista_recursiva(b_rep, ("caliente", "racha", "momentum"))
    cal_r = _buscar_lista_recursiva(r_rep, ("caliente", "racha", "momentum"))
    rez_b = _buscar_lista_recursiva(b_rep, ("rezag", "atras", "gap"))
    rez_r = _buscar_lista_recursiva(r_rep, ("rezag", "atras", "gap"))
    afi_b = _buscar_lista_recursiva(b_rep, ("afinidad", "dia_objetivo"))
    afi_r = _buscar_lista_recursiva(r_rep, ("afinidad", "dia_objetivo"))
    sb_top_b = _buscar_lista_recursiva(b_rep, ("top3_superbalotas", "sb_top", "superbalota_top", "top_sb")) or []
    sb_top_r = _buscar_lista_recursiva(r_rep, ("top3_superbalotas", "sb_top", "superbalota_top", "top_sb")) or []

    universo_3d = []
    PESO_BALOTO = 0.70
    PESO_REVANCHA = 0.30
    puntaje_global: dict[int, float] = {}
    desglose_vectores: dict[int, dict] = {}

    for b in range(1, max_b + 1):
        racha_30 = sum(1 for s in mat_b[-30:] if b in s) + sum(1 for s in mat_r[-30:] if b in s)
        gap_b = next((bk - 1 for bk in range(1, min(n_hist, 60) + 1) if b in mat_b[-bk]), 60)
        gap_r = next((bk - 1 for bk in range(1, min(n_hist, 60) + 1) if b in mat_r[-bk]), 60)
        gap_prom = round((gap_b + gap_r) / 2.0, 1)

        p_mlp_b = float(b_mlp.get("probabilidades_balotas_pct", {}).get(str(b), 11.6))
        p_mlp_r = float(r_mlp.get("probabilidades_balotas_pct", {}).get(str(b), 11.6))
        p_mlp_media = round(PESO_BALOTO * p_mlp_b + PESO_REVANCHA * p_mlp_r, 2)

        sc_ens = 0.0
        razones = []
        if b in ens_b:
            idx = ens_b.index(b)
            pts = max(10.0, 44.0 - idx * 4.5)
            sc_ens += pts
            razones.append(f"Ensamble Baloto #{idx+1} (+{pts:.0f})")
        if b in ens_r:
            idx = ens_r.index(b)
            pts = max(8.0, 30.0 - idx * 3.5)
            sc_ens += pts
            razones.append(f"Ensamble Revancha #{idx+1} (+{pts:.0f})")

        sc_mlp = round(p_mlp_media * 2.1, 1)
        if b in b_mlp.get("top10_prediccion", [])[:6] or b in r_mlp.get("top10_prediccion", [])[:6]:
            razones.append(f"Top Neuronal MLP ({p_mlp_media}% prob)")

        sc_rr = 0.0
        if b in cal_b[:4] or b in cal_r[:4]:
            sc_rr += 14.0
            razones.append("Racha Caliente 30s (+14)")
        if b in rez_b[:3] or b in rez_r[:3]:
            sc_rr += 10.0
            razones.append("Presión Rezago (+10)")

        sc_afi = 0.0
        if b in afi_b or b in afi_r:
            sc_afi += 16.0
            razones.append(f"Afinidad {reporte_ml['proximo_dia_objetivo']} (+16)")

        total_b = round(sc_ens + sc_mlp + sc_rr + sc_afi, 1)
        puntaje_global[b] = total_b

        # Determinar cuál de las 5 posiciones ordenadas es la más natural para la balota b
        mejor_pos = max(
            range(1, 6),
            key=lambda k: PESO_BALOTO * pos_bal[k]["afinidad_normalizada"][b] + PESO_REVANCHA * pos_rev[k]["afinidad_normalizada"][b],
        )

        desglose_vectores[b] = {
            "numero": b,
            "score_base": total_b,
            "vectores": {"mlp": sc_mlp, "ensamble": sc_ens, "racha_rezago": sc_rr, "afinidad": sc_afi},
            "prob_mlp_bal": p_mlp_b,
            "prob_mlp_rev": p_mlp_r,
            "prob_mlp_media": p_mlp_media,
            "racha_30": racha_30,
            "gap_prom": gap_prom,
            "posicion_natural": mejor_pos,
            "razones": razones or ["Equilibrio estructural campana"],
        }

        universo_3d.append({
            "balota": b,
            "etiqueta": f"#{b:02d}",
            "x_rezago": gap_prom,
            "y_racha30": racha_30,
            "z_prob_mlp": p_mlp_media,
            "score_total": total_b,
            "posicion_natural": mejor_pos,
            "zona": "Alta (>31 Anti-Fechas)" if b > 31 else "Central/Baja (01-31)",
        })

    # Evaluar candidatos específicos por cada Posición Ordenada k = 1..5 con banda P10-P90 real
    mat_b_ord = np.sort(df[cols_bal].dropna().to_numpy(dtype=int), axis=1)
    mat_r_ord = np.sort(df[cols_rev].dropna().to_numpy(dtype=int), axis=1)
    candidatos_por_pos: dict[int, list[dict]] = {}
    for k in range(1, 6):
        p_info_r = pos_rev[k]
        p_info_b = pos_bal[k]
        p10_k = PESO_BALOTO * float(np.percentile(mat_b_ord[:, k - 1], 10)) + PESO_REVANCHA * float(np.percentile(mat_r_ord[:, k - 1], 10))
        p90_k = PESO_BALOTO * float(np.percentile(mat_b_ord[:, k - 1], 90)) + PESO_REVANCHA * float(np.percentile(mat_r_ord[:, k - 1], 90))
        lista_k = []
        lista_k_respaldo = []
        for b in range(1, max_b + 1):
            afi_pos = PESO_BALOTO * p_info_b["afinidad_normalizada"][b] + PESO_REVANCHA * p_info_r["afinidad_normalizada"][b]
            prob_pos_pct = round(PESO_BALOTO * p_info_b["prob_posicion_pct"][b] + PESO_REVANCHA * p_info_r["prob_posicion_pct"][b], 2)
            score_posicional = round(puntaje_global[b] * (0.30 + 0.70 * afi_pos), 1)
            item = {
                "numero": b,
                "score_posicional": score_posicional,
                "score_base": puntaje_global[b],
                "prob_ocupar_posicion_pct": prob_pos_pct,
                "afinidad_posicional": round(afi_pos * 100, 1),
                "prob_mlp_bal": desglose_vectores[b]["prob_mlp_bal"],
                "prob_mlp_rev": desglose_vectores[b]["prob_mlp_rev"],
                "gap_prom": desglose_vectores[b]["gap_prom"],
                "racha_30": desglose_vectores[b]["racha_30"],
                "vectores": desglose_vectores[b]["vectores"],
                "justificacion": " | ".join(desglose_vectores[b]["razones"][:3]),
            }
            if afi_pos >= 0.08:
                lista_k_respaldo.append(item)
            if p10_k <= b <= p90_k and afi_pos >= 0.25:
                lista_k.append(item)
        if len(lista_k) < 4:
            lista_k = lista_k_respaldo
        lista_k.sort(key=lambda it: it["score_posicional"], reverse=True)
        candidatos_por_pos[k] = lista_k[:6]

    # Optimizar la combinación estrictamente creciente b1 < b2 < b3 < b4 < b5
    s_min, s_max = esquema["campana_suma"]
    s_centro = esquema["mediana_suma"]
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
                        altos = sum(1 for x in combo if x > esquema["umbral_anti_fechas"])
                        if s_min <= suma <= s_max and pares in (2, 3) and altos >= 2:
                            sc_pos = sum(
                                next(c["score_posicional"] for c in candidatos_por_pos[idx + 1] if c["numero"] == val)
                                for idx, val in enumerate(combo)
                            )
                            sc_total = sc_pos - abs(suma - s_centro) * 0.35
                            if sc_total > mejor_valor:
                                mejor_valor = sc_total
                                mejor_tupla = combo

    if not mejor_tupla:
        mejor_tupla = sorted([candidatos_por_pos[k][0]["numero"] for k in range(1, 6)])

    # Construir los 5 expedientes posicionales exhaustivos
    expedientes_posiciones = []
    for idx, num_elegido in enumerate(mejor_tupla):
        k = idx + 1
        cands_k = candidatos_por_pos[k]
        titular = next((c for c in cands_k if c["numero"] == num_elegido), cands_k[0])
        alternativas = [c for c in cands_k if c["numero"] != num_elegido][:2]
        op2 = alternativas[0]["numero"] if len(alternativas) > 0 else num_elegido
        op3 = alternativas[1]["numero"] if len(alternativas) > 1 else num_elegido

        p_r, p_b = pos_rev[k], pos_bal[k]
        rango_q = f"[{min(p_r['p25'], p_b['p25']):02d} – {max(p_r['p75'], p_b['p75']):02d}]"
        mediana_k = int(round(PESO_BALOTO * p_b["mediana"] + PESO_REVANCHA * p_r["mediana"]))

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
            "prob_mlp_bal": titular["prob_mlp_bal"],
            "prob_mlp_rev": titular["prob_mlp_rev"],
            "gap_prom": titular["gap_prom"],
            "racha_30": titular["racha_30"],
            "vectores": titular["vectores"],
            "justificacion": titular["justificacion"],
            "top5_candidatos_posicion": cands_k[:5],
        })

    # Expediente #6: Superbalota (01..16)
    cands_sb = []
    for sb in range(1, max_sb + 1):
        sc_sb = 0.0
        raz_sb = []
        if sb in sb_top_b:
            idx = sb_top_b.index(sb)
            pts = 45.0 - idx * 10.0
            sc_sb += pts
            raz_sb.append(f"Ensamble SB Baloto #{idx+1} (+{pts:.0f})")
        if sb in sb_top_r:
            idx = sb_top_r.index(sb)
            pts = 30.0 - idx * 7.0
            sc_sb += pts
            raz_sb.append(f"Ensamble SB Revancha #{idx+1} (+{pts:.0f})")

        p_sb_r = float(r_mlp.get("probabilidades_sb_pct", {}).get(str(sb), 6.25))
        p_sb_b = float(b_mlp.get("probabilidades_sb_pct", {}).get(str(sb), 6.25))
        sc_mlp_sb = round((PESO_BALOTO * p_sb_b + PESO_REVANCHA * p_sb_r) * 3.2, 1)
        sc_sb += sc_mlp_sb
        if sb in b_mlp.get("sb_top4_prediccion", [])[:3] or sb in r_mlp.get("sb_top4_prediccion", [])[:3]:
            raz_sb.append(f"MLP SB (Bal {p_sb_b}% / Rev {p_sb_r}%)")

        cands_sb.append({
            "numero": sb,
            "score_posicional": round(sc_sb, 1),
            "prob_mlp_bal": p_sb_b,
            "prob_mlp_rev": p_sb_r,
            "justificacion": " | ".join(raz_sb) or "Distribución uniforme SB",
        })

    cands_sb.sort(key=lambda x: x["score_posicional"], reverse=True)
    sb_titular = cands_sb[0]

    from datetime import datetime as _dt
    resultado = {
        "fecha_ejecucion": _dt.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ultimo_sorteo_base": diag_mlp.get("ultimo_sorteo_base"),
        "ultima_fecha_base": diag_mlp.get("ultima_fecha_base"),
        "pesos_modalidad": {"Baloto": PESO_BALOTO, "Revancha": PESO_REVANCHA},
        "esquema_estandar": esquema,
        "jugada_maestra": {
            "numeros": mejor_tupla,
            "sb": sb_titular["numero"],
            "sb_alt1": cands_sb[1]["numero"],
            "sb_alt2": cands_sb[2]["numero"],
            "sb_score": sb_titular["score_posicional"],
            "sb_justificacion": sb_titular["justificacion"],
            "suma": sum(mejor_tupla),
            "paridad": f"{sum(1 for x in mejor_tupla if x % 2 == 0)}P/{sum(1 for x in mejor_tupla if x % 2 != 0)}I",
            "altos": sum(1 for x in mejor_tupla if x > esquema["umbral_anti_fechas"]),
        },
        "expedientes_6_posiciones": expedientes_posiciones,
        "expediente_superbalota": {
            "titulo": "Posición #6 — Superbalota (Control Máximo 01–16)",
            "numero_fijado": sb_titular["numero"],
            "opcion_2": cands_sb[1]["numero"],
            "opcion_3": cands_sb[2]["numero"],
            "score_posicional": sb_titular["score_posicional"],
            "prob_mlp_bal": sb_titular["prob_mlp_bal"],
            "prob_mlp_rev": sb_titular["prob_mlp_rev"],
            "justificacion": sb_titular["justificacion"],
            "top5_candidatos_sb": cands_sb[:5],
        },
        "universo_3d": universo_3d,
    }

    out_path = Path("docs/diagnostico_estandar.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    return resultado


if __name__ == "__main__":
    res = ejecutar_motor_estandar()
    jm = res["jugada_maestra"]
    print("=" * 84)
    print(f"MOTOR ESTANDAR COMERCIAL — JUGADA MAESTRA: {jm['numeros']} | SB: {jm['sb']:02d} (Suma {jm['suma']}, {jm['paridad']})")
    print("=" * 84)
    for exp in res["expedientes_6_posiciones"]:
        print(
            f"  {exp['titulo']} | Rango P25-P75: {exp['rango_cuartil_p25_p75']} | "
            f"Fijada: #{exp['numero_fijado']:02d} ({exp['score_posicional']} pts, Prob Pos: {exp['prob_ocupar_posicion_pct']}%) | "
            f"Op.2: #{exp['opcion_2']:02d} | Op.3: #{exp['opcion_3']:02d}"
        )
    sb_e = res["expediente_superbalota"]
    print(
        f"  {sb_e['titulo']} | Fijada: #{sb_e['numero_fijado']:02d} ({sb_e['score_posicional']} pts) | "
        f"Op.2: #{sb_e['opcion_2']:02d} | Op.3: #{sb_e['opcion_3']:02d}"
    )
