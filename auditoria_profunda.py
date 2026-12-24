import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BITACORA_PATH = Path("data/bitacora_predicciones.json")
OUT_PATH = Path("docs/auditoria_profunda.json")
CSV_PATH = Path("data/historico_baloto.csv")


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Intervalo de confianza de Wilson al 95% para una proporción binomial."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z**2) / n
    centro = (p + (z**2) / (2 * n)) / denom
    margen = (z / denom) * math.sqrt((p * (1 - p) / n) + (z**2) / (4 * n**2))
    return (round(max(0.0, centro - margen) * 100, 2), round(min(1.0, centro + margen) * 100, 2))


def ols_pendiente(y: np.ndarray) -> tuple[float, float]:
    """Regresión lineal OLS simple: devuelve (pendiente por paso, R^2)."""
    m = len(y)
    if m < 4 or np.std(y) == 0:
        return (0.0, 0.0)
    x = np.arange(m, dtype=float)
    x_c = x - x.mean()
    y_c = y - y.mean()
    denom = float(np.dot(x_c, x_c))
    if denom == 0:
        return (0.0, 0.0)
    beta = float(np.dot(x_c, y_c) / denom)
    y_hat = y.mean() + beta * x_c
    ss_tot = float(np.dot(y_c, y_c))
    ss_res = float(np.dot(y - y_hat, y - y_hat))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    return (round(beta, 5), round(max(0.0, r2), 4))


def calibracion_shrinkage_brier(probs_raw: np.ndarray, y_true: np.ndarray, p0: float) -> float:
    """
    Factor alpha* que minimiza el Brier Score: d/d(alpha) sum((p0 + alpha*(p - p0) - y)^2) = 0.
    Evita picos sobreajustados como 38% en Superbalota cuando el modelo no supera al azar.
    """
    diff = probs_raw - p0
    denom = float(np.dot(diff, diff))
    if denom < 1e-9:
        return 0.0
    alpha = float(np.dot(diff, y_true - p0) / denom)
    return float(np.clip(alpha, 0.0, 1.0))


def chi2_uniformidad(conteos: np.ndarray, esperado: float) -> dict:
    """Estadístico Chi-cuadrado de uniformidad del bombo y aproximación de p-value si scipy existe."""
    stat = float(np.sum(((conteos - esperado) ** 2) / esperado))
    df_g = int(len(conteos) - 1)
    p_val = None
    try:
        from scipy.stats import chi2
        p_val = round(float(chi2.sf(stat, df_g)), 4)
    except Exception:
        pass
    return {
        "chi2_stat": round(stat, 2),
        "grados_libertad": df_g,
        "p_value": p_val,
        "interpretacion": (
            "Sin desviación significativa frente al azar uniforme (p >= 0.05)"
            if (p_val is not None and p_val >= 0.05)
            else ("Posible desviación estadística (requiere validación extra)" if p_val is not None else "Instala scipy para p-value exacto")
        ),
    }


def _tramo_gap(g: int) -> str:
    if g <= 3:
        return "0-3"
    if g <= 8:
        return "4-8"
    if g <= 15:
        return "9-15"
    return "16+"


def _construir_matriz_presencia(mat_sorteos: np.ndarray, universo: int) -> np.ndarray:
    """Matriz binaria (T x universo) indicando si cada bola cayó en cada sorteo."""
    t_len = mat_sorteos.shape[0]
    bin_mat = np.zeros((t_len, universo), dtype=float)
    for t in range(t_len):
        for num in mat_sorteos[t]:
            if 1 <= num <= universo:
                bin_mat[t, int(num) - 1] = 1.0
    return bin_mat


def _logreg_walk_forward_calibrada(
    bin_mat: np.ndarray,
    p0: float,
    wf_window: int = 80,
) -> tuple[np.ndarray, float, float, float]:
    """
    Entrena una Regresión Logística pooled estrictamente con lags (sin fuga de datos).
    Devuelve: (probs_proximo_sorteo, alpha_shrinkage, brier_raw, brier_calibrado).
    """
    t_len, u = bin_mat.shape
    # Construir dataset pooled (t, bola) usando solo historial < t
    inicio = 60
    x_rows, y_rows, t_idx, b_idx = [], [], [], []
    gaps = np.zeros(u, dtype=float)

    # Inicializar gaps hasta t = inicio - 1
    for t in range(inicio):
        gaps = np.where(bin_mat[t] > 0.5, 1.0, gaps + 1.0)

    for t in range(inicio, t_len):
        f10 = bin_mat[t - 10:t].mean(axis=0)
        f30 = bin_mat[t - 30:t].mean(axis=0)
        f60 = bin_mat[t - 60:t].mean(axis=0)
        vel = f10 - f30  # Derivada discreta 1er orden rezagada
        for b in range(u):
            x_rows.append([gaps[b], f10[b], f30[b], f60[b], vel[b]])
            y_rows.append(bin_mat[t, b])
            t_idx.append(t)
            b_idx.append(b)
        gaps = np.where(bin_mat[t] > 0.5, 1.0, gaps + 1.0)

    # Features del próximo sorteo (t = t_len)
    f10_now = bin_mat[-10:].mean(axis=0)
    f30_now = bin_mat[-30:].mean(axis=0)
    f60_now = bin_mat[-60:].mean(axis=0)
    x_next = np.column_stack([gaps, f10_now, f30_now, f60_now, f10_now - f30_now])

    x_all = np.array(x_rows, dtype=float)
    y_all = np.array(y_rows, dtype=float)
    t_arr = np.array(t_idx, dtype=int)

    corte_wf = max(inicio + 100, t_len - wf_window)
    mask_tr = t_arr < corte_wf
    mask_val = t_arr >= corte_wf

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_all[mask_tr])
    x_val = scaler.transform(x_all[mask_val])
    y_val = y_all[mask_val]

    clf = LogisticRegression(alpha=20.0, max_iter=300)
    clf.fit(x_tr, y_all[mask_tr])
    p_val = clf.predict_proba(x_val)[:, 1]

    alpha = calibracion_shrinkage_brier(p_val, y_val, p0)
    p_val_cal = p0 + alpha * (p_val - p0)
    brier_raw = float(np.mean((p_val - y_val) ** 2))
    brier_cal = float(np.mean((p_val_cal - y_val) ** 2))

    # Reentrenar con todo el historial para el pronóstico t+1
    scaler_full = StandardScaler()
    x_full = scaler_full.fit_transform(x_all)
    clf.fit(x_full, y_all)
    p_next_raw = clf.predict_proba(scaler_full.transform(x_next))[:, 1]
    p_next_cal = p0 + alpha * (p_next_raw - p0)
    return p_next_cal, round(alpha, 4), round(brier_raw, 5), round(brier_cal, 5)


def auditar_grupo(mat_sorteos: np.ndarray, universo: int, k_por_sorteo: int) -> dict:
    """Calcula el expediente matemático completo por bola para Balotas (43) o Superbalota (16)."""
    t_len = mat_sorteos.shape[0]
    bin_mat = _construir_matriz_presencia(mat_sorteos, universo)
    p0 = k_por_sorteo / float(universo)
    brier_base = round(p0 * (1.0 - p0), 5)

    conteos = bin_mat.sum(axis=0)
    test_unif = chi2_uniformidad(conteos, t_len * p0)

    # Regresión logística calibrada (sin fuga)
    p_logreg, alpha_lr, brier_raw, brier_cal = _logreg_walk_forward_calibrada(bin_mat, p0)

    # Hazard rate empírico global por tramo de gap (convención unificada 0-based)
    hazard_num = {"0-3": 0, "4-8": 0, "9-15": 0, "16+": 0}
    hazard_den = {"0-3": 0, "4-8": 0, "9-15": 0, "16+": 0}
    g_run = np.zeros(universo, dtype=int)
    for t in range(t_len):
        if t >= 30:
            for b in range(universo):
                tr = _tramo_gap(int(g_run[b]))
                hazard_den[tr] += 1
                if bin_mat[t, b] > 0.5:
                    hazard_num[tr] += 1
        g_run = np.where(bin_mat[t] > 0.5, 0, g_run + 1)

    hazard_pct = {
        tr: round((hazard_num[tr] / hazard_den[tr]) * 100, 2) if hazard_den[tr] > 0 else round(p0 * 100, 2)
        for tr in hazard_num
    }

    # CDF Posicional exacta para sorteos principales (k_por_sorteo > 1)
    cdf_posicional: dict[int, dict[int, float]] = {}
    if k_por_sorteo > 1:
        mat_ord = np.sort(mat_sorteos, axis=1)
        for k in range(k_por_sorteo):
            col_k = mat_ord[:, k]
            frec_k = np.bincount(col_k, minlength=universo + 1)[1:] / float(t_len)
            cdf_k = np.cumsum(frec_k)
            cdf_posicional[k + 1] = {b: round(float(cdf_k[b - 1]) * 100, 2) for b in range(1, universo + 1)}

    # Expediente individual de cada número
    expedientes = {}
    for b in range(1, universo + 1):
        serie = bin_mat[:, b - 1]
        k_hits = int(serie.sum())
        ci_lo, ci_hi = wilson_ci(k_hits, t_len)
        std_esp = math.sqrt(t_len * p0 * (1.0 - p0))
        z_unif = round((k_hits - t_len * p0) / std_esp, 2) if std_esp > 0 else 0.0

        # Gap actual
        idx_hits = np.where(serie > 0.5)[0]
        gap_actual = int((t_len - 1) - idx_hits[-1]) if len(idx_hits) > 0 else t_len

        # Derivadas discretas de tasa de aparición
        f15 = float(serie[-15:].mean()) if t_len >= 15 else float(serie.mean())
        f30 = float(serie[-30:].mean()) if t_len >= 30 else float(serie.mean())
        f15_prev = float(serie[-30:-15].mean()) if t_len >= 30 else f15
        f30_prev = float(serie[-45:-15].mean()) if t_len >= 45 else f30
        vel_1 = f15 - f30            # 1ra derivada discreta
        vel_prev = f15_prev - f30_prev
        acel_2 = vel_1 - vel_prev    # 2da derivada discreta

        # Pendiente OLS sobre bloques deslizantes (últimos 150 sorteos)
        sub = serie[-150:] if t_len > 150 else serie
        vent = np.array([sub[i:i + 15].mean() for i in range(0, len(sub) - 14, 5)], dtype=float)
        pend_ols, r2_ols = ols_pendiente(vent)

        # Integral acumulada de exceso (últimos 100 sorteos): sum(real - esperado)
        sub_100 = serie[-100:] if t_len > 100 else serie
        integral_exceso = round(float(np.sum(np.cumsum(sub_100 - p0)) / len(sub_100)), 2)

        item = {
            "numero": b,
            "frec_abs": k_hits,
            "frec_pct": round((k_hits / t_len) * 100, 2),
            "esperado_pct": round(p0 * 100, 2),
            "wilson_95_pct": [ci_lo, ci_hi],
            "z_score_uniforme": z_unif,
            "gap_actual": gap_actual,
            "hazard_tramo_pct": hazard_pct[_tramo_gap(gap_actual)],
            "derivada_1_velocidad_pct": round(vel_1 * 100, 2),
            "derivada_2_aceleracion_pct": round(acel_2 * 100, 2),
            "regresion_ols_pendiente_pct": round(pend_ols * 100, 3),
            "regresion_ols_r2": r2_ols,
            "integral_exceso_100s": integral_exceso,
            "prob_logreg_calibrada_pct": round(float(p_logreg[b - 1]) * 100, 2),
        }
        if cdf_posicional:
            item["cdf_posicional_pct"] = {f"P{k}": cdf_posicional[k][b] for k in cdf_posicional}
        expedientes[str(b)] = item

    return {
        "muestra_sorteos": t_len,
        "prob_uniforme_pct": round(p0 * 100, 2),
        "brier_baseline_azar": brier_base,
        "brier_logreg_sin_calibrar": brier_raw,
        "brier_logreg_calibrado": brier_cal,
        "alpha_shrinkage_optimo": alpha_lr,
        "test_uniformidad_chi2": test_unif,
        "hazard_global_por_gap_pct": hazard_pct,
        "expedientes_por_numero": expedientes,
    }


def evaluar_bitacora_feedback(df: pd.DataFrame) -> dict:
    """Audita predicciones reales contra sorteos ya caídos (CSV MySQL primero, JSON como respaldo)."""
    bit_csv = Path("reports/bitacora_seguimiento.csv")
    col_s_csv = next((c for c in df.columns if "sorteo" in c.lower()), None)
    mapa_csv = (
        {int(row[col_s_csv]): row for _, row in df.iterrows() if pd.notna(row[col_s_csv])}
        if col_s_csv
        else {}
    )
    if bit_csv.exists():
        df_raw = pd.read_csv(bit_csv, encoding="utf-8-sig")
        if len(df_raw) > 0:
            from pagos_baloto import clasificar_premio

            n_brutas = int(len(df_raw))
            orden_cols = [c for c in ("fecha_registro", "id") if c in df_raw.columns]
            if orden_cols:
                df_raw = df_raw.sort_values(orden_cols, ascending=True)
            llave = [c for c in ("sorteo_objetivo", "juego", "origen", "estrategia") if c in df_raw.columns]
            df_bit = df_raw.drop_duplicates(subset=llave, keep="first") if llave else df_raw
            duplicados_omitidos = n_brutas - int(len(df_bit))

            evaluadas = []
            hits_pagos = 0
            for _, row_b in df_bit.iterrows():
                if pd.isna(row_b.get("sorteo_objetivo")):
                    continue
                s_id = int(float(row_b["sorteo_objetivo"]))
                if s_id not in mapa_csv:
                    continue
                row = mapa_csv[s_id]
                juego_lbl = str(row_b.get("juego", "Baloto"))
                pref = "Revancha_" if juego_lbl.lower().startswith("rev") else "Baloto_"
                reales = {int(row[f"{pref}{i}"]) for i in range(1, 6)}
                sb_real = int(row[f"{pref}SB"])
                nums_raw = "" if pd.isna(row_b.get("numeros")) else str(row_b.get("numeros"))
                jugados = {int(x.strip()) for x in nums_raw.split("-") if x.strip().isdigit()}
                sb_val = int(float(row_b["superbalota"])) if pd.notna(row_b.get("superbalota")) else -1
                aciertos = sorted(reales & jugados)
                sb_hit = (sb_val == sb_real)
                cat_premio, nivel, _ = clasificar_premio(len(aciertos), sb_hit, juego_lbl)
                if nivel > 0:
                    hits_pagos += 1
                evaluadas.append({
                    "sorteo": s_id,
                    "juego": juego_lbl,
                    "origen": str(row_b.get("origen", "ML_AUTO")),
                    "estrategia": str(row_b.get("estrategia", "")),
                    "aciertos_balotas": len(aciertos),
                    "numeros_acertados": aciertos,
                    "sb_acertada": sb_hit,
                    "categoria_premio": cat_premio,
                    "nivel_premio": nivel,
                })

            n_ev = len(evaluadas)
            n_sorteos_unicos = len({e["sorteo"] for e in evaluadas})
            return {
                "fuente": str(bit_csv),
                "total_registradas": int(len(df_bit)),
                "duplicados_omitidos": duplicados_omitidos,
                "evaluadas": n_ev,
                "sorteos_unicos_evaluados": n_sorteos_unicos,
                "hits_con_premio": hits_pagos,
                "detalle": evaluadas,
                "peso_adaptativo_nota": (
                    f"Muestra ejecutada baja (N={n_sorteos_unicos} sorteos únicos, {n_ev} jugadas evaluadas): aplicar fuerte shrinkage hacia el prior uniforme hasta superar N>=20 sorteos."
                    if n_sorteos_unicos < 20
                    else f"Muestra suficiente ({n_sorteos_unicos} sorteos únicos) para ponderación adaptativa Hedge."
                ),
            }

    if not BITACORA_PATH.exists():
        plantilla = {
            "nota": "Registra aquí tus predicciones ejecutadas antes de cada sorteo.",
            "predicciones": [],
        }
        BITACORA_PATH.parent.mkdir(parents=True, exist_ok=True)
        BITACORA_PATH.write_text(json.dumps(plantilla, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"total_registradas": 0, "evaluadas": 0, "detalle": [], "peso_adaptativo_nota": "Bitácora inicializada"}

    data = json.loads(BITACORA_PATH.read_text(encoding="utf-8"))
    col_s = next((c for c in df.columns if "sorteo" in c.lower()), None)
    if not col_s:
        return {"total_registradas": len(data.get("predicciones", [])), "evaluadas": 0, "detalle": []}

    mapa_sorteos = {int(row[col_s]): row for _, row in df.iterrows() if pd.notna(row[col_s])}
    evaluadas = []
    for pred in data.get("predicciones", []):
        s_id = int(pred["sorteo"])
        if s_id not in mapa_sorteos:
            continue
        row = mapa_sorteos[s_id]
        pref = "Revancha_" if pred.get("juego", "Baloto").lower().startswith("rev") else "Baloto_"
        reales = {int(row[f"{pref}{i}"]) for i in range(1, 6)}
        sb_real = int(row[f"{pref}SB"])
        jugados = {int(x) for x in pred.get("jugada", [])}
        aciertos = sorted(reales & jugados)
        sb_hit = (int(pred.get("sb", -1)) == sb_real)
        evaluadas.append({
            "sorteo": s_id,
            "juego": pred.get("juego", "Baloto"),
            "aciertos_balotas": len(aciertos),
            "numeros_acertados": aciertos,
            "sb_acertada": sb_hit,
        })

    n_ev = len(evaluadas)
    return {
        "total_registradas": len(data.get("predicciones", [])),
        "evaluadas": n_ev,
        "detalle": evaluadas,
        "peso_adaptativo_nota": (
            f"Muestra ejecutada baja (N={n_ev}): aplicar fuerte shrinkage hacia el prior uniforme hasta superar N>=20."
            if n_ev < 20 else "Muestra suficiente para ponderación adaptativa Hedge."
        ),
    }


def main() -> None:
    df = pd.read_csv(CSV_PATH, sep=None, engine="python", encoding="utf-8-sig")
    col_s = next((c for c in df.columns if "sorteo" in c.lower()), None)
    if col_s:
        df = df.sort_values(col_s, ascending=True).reset_index(drop=True)

    from datetime import datetime as _dt
    ultimo_s = int(df[col_s].dropna().iloc[-1]) if col_s and len(df[col_s].dropna()) > 0 else None
    cols_f = [c for c in df.columns if "fecha" in c.lower()]
    ultima_f = str(df[cols_f[0]].dropna().iloc[-1]) if cols_f and len(df[cols_f[0]].dropna()) > 0 else None
    resultado = {
        "fecha_ejecucion": _dt.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ultimo_sorteo_base": ultimo_s,
        "ultima_fecha_base": ultima_f,
        "gap_convencion": "0-based (0 = salio en el ultimo sorteo)",
        "juegos": {},
        "bitacora_feedback": evaluar_bitacora_feedback(df),
    }
    for juego in ("Baloto", "Revancha"):
        cols_b = [f"{juego}_{i}" for i in range(1, 6)]
        col_sb = f"{juego}_SB"
        mat_b = df[cols_b].dropna().to_numpy(dtype=int)
        mat_sb = df[[col_sb]].dropna().to_numpy(dtype=int)
        res_b = auditar_grupo(mat_b, universo=43, k_por_sorteo=5)
        res_sb = auditar_grupo(mat_sb, universo=16, k_por_sorteo=1)
        resultado["juegos"][juego] = {"balotas": res_b, "superbalota": res_sb}

        print("=" * 80)
        print(f"AUDITORÍA PROFUNDA — {juego.upper()} ({res_b['muestra_sorteos']} sorteos)")
        print(
            f"  Balotas -> Chi2={res_b['test_uniformidad_chi2']['chi2_stat']} "
            f"(p={res_b['test_uniformidad_chi2']['p_value']}) | "
            f"Brier Azar={res_b['brier_baseline_azar']} | "
            f"Brier LR Raw={res_b['brier_logreg_sin_calibrar']} | "
            f"Brier LR Cal={res_b['brier_logreg_calibrado']} | "
            f"alpha*={res_b['alpha_shrinkage_optimo']}"
        )
        print(
            f"  SB      -> Chi2={res_sb['test_uniformidad_chi2']['chi2_stat']} "
            f"(p={res_sb['test_uniformidad_chi2']['p_value']}) | "
            f"Brier Azar={res_sb['brier_baseline_azar']} | "
            f"Brier LR Cal={res_sb['brier_logreg_calibrado']} | "
            f"alpha*={res_sb['alpha_shrinkage_optimo']}"
        )
        print(f"  Hazard Balotas por atraso (%): {res_b['hazard_global_por_gap_pct']}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nOK: Expedientes guardados en {OUT_PATH}")
    print(f"OK: Bitácora feedback desde {resultado['bitacora_feedback'].get('fuente', BITACORA_PATH)} ({resultado['bitacora_feedback']['peso_adaptativo_nota']})")


if __name__ == "__main__":
    main()
