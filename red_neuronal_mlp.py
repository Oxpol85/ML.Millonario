"""Red Neuronal Dual de 4 instancias independientes calibradas + backtest de pagos."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from pagos_baloto import COSTO_JUEGO_COP, clasificar_premio, esperado_azar_por_boleto


def _cargar_sorteos_y_sb(
    juego: str,
) -> tuple[list[set[int]], list[int], list[str], int | None, str | None]:
    """Separa estrictamente las 5 balotas y la Superbalota de Baloto o Revancha."""
    archivo = Path("data/historico_baloto.csv")
    df = pd.read_csv(archivo, sep=None, engine="python", encoding="utf-8-sig")

    cols_sorteo = [
        c for c in df.columns if "sorteo" in c.lower() and pd.api.types.is_numeric_dtype(df[c])
    ]
    if cols_sorteo:
        df = df.sort_values(cols_sorteo[0], ascending=True).reset_index(drop=True)

    es_rev = juego.lower() == "revancha"
    num_cols = [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not any(k in c.lower() for k in ("sorteo", "pos", "ano", "year", "mes", "dia"))
    ]

    pref = "Revancha_" if es_rev else "Baloto_"
    bal_cols = [f"{pref}{i}" for i in range(1, 6) if f"{pref}{i}" in df.columns]
    sb_cols = [f"{pref}SB"] if f"{pref}SB" in df.columns else []

    if len(bal_cols) < 5:
        bal_all = [
            c for c in num_cols if "sb" not in c.lower() and 1 <= df[c].min() and 18 <= df[c].max() <= 99
        ]
        bal_cols = bal_all[5:10] if (es_rev and len(bal_all) >= 10) else bal_all[:5]
    if not sb_cols:
        sb_all = [
            c for c in num_cols if "sb" in c.lower() or (1 <= df[c].min() and 14 <= df[c].max() <= 16)
        ]
        sb_cols = [sb_all[1]] if (es_rev and len(sb_all) >= 2) else [sb_all[0]]

    bal_cols = bal_cols[:5]
    sb_col = sb_cols[0]

    cols_fecha = [c for c in df.columns if "fecha" in c.lower()]
    cols_keep = bal_cols + [sb_col]
    extra = ([cols_sorteo[0]] if cols_sorteo else []) + ([cols_fecha[0]] if cols_fecha else [])
    sub = df[cols_keep + extra].dropna(subset=cols_keep).reset_index(drop=True)

    sorteos = [{int(row[c]) for c in bal_cols} for _, row in sub.iterrows()]
    sbs = [int(row[sb_col]) for _, row in sub.iterrows()]
    ultimo_sorteo = int(sub[cols_sorteo[0]].iloc[-1]) if cols_sorteo else None
    ultima_fecha = str(sub[cols_fecha[0]].iloc[-1]) if cols_fecha else None
    return sorteos, sbs, cols_keep, ultimo_sorteo, ultima_fecha


def _construir_series_balotas(
    sorteos: list[set[int]], ini_train: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construye features O(T) para todos los sorteos >= ini_train y X_next (gap 0-based)."""
    n_total = len(sorteos)
    c15 = np.zeros(44, dtype=np.int32)
    c40 = np.zeros(44, dtype=np.int32)
    c_hist = np.zeros(44, dtype=np.int32)
    last_seen = np.full(44, -10**9, dtype=np.int32)

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []

    def _snapshot(t: int) -> np.ndarray:
        mat = np.empty((43, 7), dtype=np.float32)
        inv_t = 1.0 / float(t)
        for b in range(1, 44):
            gap_raw = (t - 1) - last_seen[b]
            gap = 50 if gap_raw < 0 or gap_raw > 50 else gap_raw
            mat[b - 1, 0] = c15[b] / 15.0
            mat[b - 1, 1] = c40[b] / 40.0
            mat[b - 1, 2] = gap / 50.0
            mat[b - 1, 3] = c_hist[b] * inv_t
            mat[b - 1, 4] = float(b % 2)
            mat[b - 1, 5] = 1.0 if b > 31 else 0.0
            mat[b - 1, 6] = b / 43.0
        return mat

    for t in range(n_total):
        if t >= ini_train:
            X_list.append(_snapshot(t))
            yt = np.zeros(43, dtype=np.int32)
            for b in sorteos[t]:
                if 1 <= b <= 43:
                    yt[b - 1] = 1
            y_list.append(yt)

        for b in sorteos[t]:
            if 1 <= b <= 43:
                c15[b] += 1
                c40[b] += 1
                c_hist[b] += 1
                last_seen[b] = t
        if t >= 15:
            for b in sorteos[t - 15]:
                if 1 <= b <= 43:
                    c15[b] -= 1
        if t >= 40:
            for b in sorteos[t - 40]:
                if 1 <= b <= 43:
                    c40[b] -= 1

    X_next = _snapshot(n_total)
    return np.stack(X_list, axis=0), np.stack(y_list, axis=0), X_next


def _construir_series_sb(
    sbs: list[int], ini_train: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construye features O(T) para Superbalota (01..16, gap 0-based)."""
    n_total = len(sbs)
    c20 = np.zeros(17, dtype=np.int32)
    c50 = np.zeros(17, dtype=np.int32)
    c_hist = np.zeros(17, dtype=np.int32)
    last_seen = np.full(17, -10**9, dtype=np.int32)

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []

    def _snapshot(t: int) -> np.ndarray:
        mat = np.empty((16, 6), dtype=np.float32)
        inv_t = 1.0 / float(t)
        for sb in range(1, 17):
            gap_raw = (t - 1) - last_seen[sb]
            gap = 35 if gap_raw < 0 or gap_raw > 35 else gap_raw
            mat[sb - 1, 0] = c20[sb] / 20.0
            mat[sb - 1, 1] = c50[sb] / 50.0
            mat[sb - 1, 2] = gap / 35.0
            mat[sb - 1, 3] = c_hist[sb] * inv_t
            mat[sb - 1, 4] = float(sb % 2)
            mat[sb - 1, 5] = sb / 16.0
        return mat

    for t in range(n_total):
        if t >= ini_train:
            X_list.append(_snapshot(t))
            yt = np.zeros(16, dtype=np.int32)
            if 1 <= sbs[t] <= 16:
                yt[sbs[t] - 1] = 1
            y_list.append(yt)

        val = sbs[t]
        if 1 <= val <= 16:
            c20[val] += 1
            c50[val] += 1
            c_hist[val] += 1
            last_seen[val] = t
        if t >= 20 and 1 <= sbs[t - 20] <= 16:
            c20[sbs[t - 20]] -= 1
        if t >= 50 and 1 <= sbs[t - 50] <= 16:
            c50[sbs[t - 50]] -= 1

    X_next = _snapshot(n_total)
    return np.stack(X_list, axis=0), np.stack(y_list, axis=0), X_next


def _normalizar_suma_exacta_logit(probs: np.ndarray, k_objetivo: int) -> np.ndarray:
    """Proyecta probabilidades independientes al rango (0, 1) con suma EXACTA k_objetivo."""
    p = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    lo, hi = -25.0, 25.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        z = np.clip(logits + mid, -40.0, 40.0)
        s = float(np.sum(1.0 / (1.0 + np.exp(-z))))
        if s < k_objetivo:
            lo = mid
        else:
            hi = mid
    delta = 0.5 * (lo + hi)
    z = np.clip(logits + delta, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _ajustar_alpha_brier(y_true: np.ndarray, q_norm: np.ndarray, p0: float) -> float:
    """Solución analítica óptima de contracción hacia el prior uniforme p0."""
    diff = q_norm - p0
    denom = float(np.sum(diff * diff))
    if denom <= 1e-12:
        return 0.0
    alpha = float(np.sum((y_true - p0) * diff) / denom)
    return float(np.clip(alpha, 0.0, 1.0))


def _evaluar_cabezal_wf(
    X_all: np.ndarray,
    y_all: np.ndarray,
    X_next: np.ndarray,
    universo: int,
    k_objetivo: int,
    hidden: tuple[int, int],
    alpha_l2: float,
    max_iter: int,
    seed: int,
    n_oos_target: int,
    bloque: int = 75,
) -> dict:
    """Evalúa un cabezal en walk-forward expansivo usando todo el histórico disponible."""
    n_rows = X_all.shape[0]
    p0 = float(k_objetivo) / float(universo)
    brier_azar = p0 * (1.0 - p0)

    corte_ini = max(60, n_rows - n_oos_target)
    limites = list(range(corte_ini, n_rows, bloque))
    if limites[-1] < n_rows:
        limites.append(n_rows)
    if len(limites) >= 3 and (limites[-1] - limites[-2]) < 20:
        limites.pop(-2)

    oos_y_list: list[np.ndarray] = []
    oos_raw_list: list[np.ndarray] = []
    oos_norm_list: list[np.ndarray] = []
    cal_y_list: list[np.ndarray] = []
    cal_p_list: list[np.ndarray] = []

    hist_y: list[np.ndarray] = []
    hist_q: list[np.ndarray] = []

    for fold_idx in range(len(limites) - 1):
        i_start, i_end = limites[fold_idx], limites[fold_idx + 1]
        X_tr = X_all[:i_start].reshape(-1, X_all.shape[2])
        y_tr = y_all[:i_start].reshape(-1)
        X_te = X_all[i_start:i_end].reshape(-1, X_all.shape[2])
        y_te_2d = y_all[i_start:i_end]

        scaler = StandardScaler()
        print(f"    fold {fold_idx+1}/{len(limites)-1} | u={universo} k={k_objetivo} [{i_start}->{i_end}]...", flush=True)
        mlp = MLPClassifier(
            hidden_layer_sizes=hidden,
            activation="relu",
            alpha=alpha_l2,
            batch_size=1024,
            learning_rate_init=0.003,
            max_iter=min(max_iter, 45),
            tol=1e-3,
            n_iter_no_change=5,
            early_stopping=False,
            random_state=seed,
        )
        mlp.fit(scaler.fit_transform(X_tr), y_tr)
        p_raw_2d = mlp.predict_proba(scaler.transform(X_te))[:, 1].reshape(i_end - i_start, universo)
        q_norm_2d = np.stack(
            [_normalizar_suma_exacta_logit(p_raw_2d[j], k_objetivo) for j in range(p_raw_2d.shape[0])],
            axis=0,
        )

        # Calibración causal: fold 0 sirve como base inicial; folds >= 1 se calibran solo con pasado OOS
        if fold_idx >= 1 and hist_y:
            alpha_f = _ajustar_alpha_brier(np.concatenate(hist_y), np.concatenate(hist_q), p0)
            p_cal_2d = (1.0 - alpha_f) * p0 + alpha_f * q_norm_2d
            cal_y_list.append(y_te_2d)
            cal_p_list.append(p_cal_2d)

        hist_y.append(y_te_2d.reshape(-1))
        hist_q.append(q_norm_2d.reshape(-1))
        oos_y_list.append(y_te_2d)
        oos_raw_list.append(p_raw_2d)
        oos_norm_list.append(q_norm_2d)

    oos_y = np.concatenate(oos_y_list, axis=0)
    oos_raw = np.concatenate(oos_raw_list, axis=0)
    oos_norm = np.concatenate(oos_norm_list, axis=0)

    brier_raw = float(brier_score_loss(oos_y.reshape(-1), np.clip(oos_raw.reshape(-1), 0.0, 1.0)))
    brier_norm = float(brier_score_loss(oos_y.reshape(-1), np.clip(oos_norm.reshape(-1), 0.0, 1.0)))
    alpha_final = _ajustar_alpha_brier(oos_y.reshape(-1), oos_norm.reshape(-1), p0)

    if cal_y_list:
        cal_y = np.concatenate(cal_y_list, axis=0)
        cal_p = np.concatenate(cal_p_list, axis=0)
        brier_cal = float(brier_score_loss(cal_y.reshape(-1), np.clip(cal_p.reshape(-1), 0.0, 1.0)))
        n_oos_cal = int(cal_y.shape[0])
    else:
        brier_cal = brier_azar
        n_oos_cal = 0

    # Entrenamiento final sobre TODO el histórico disponible [ini_train .. n_total)
    X_full = X_all.reshape(-1, X_all.shape[2])
    y_full = y_all.reshape(-1)
    sc_full = StandardScaler()
    print(f"    fit final full | u={universo} k={k_objetivo} ({n_rows} sorteos)...", flush=True)
    mlp_full = MLPClassifier(
        hidden_layer_sizes=hidden,
        activation="relu",
        alpha=alpha_l2,
        batch_size=1024,
        learning_rate_init=0.003,
        max_iter=min(max_iter, 45),
        tol=1e-3,
        n_iter_no_change=5,
        early_stopping=False,
        random_state=seed,
    )
    mlp_full.fit(sc_full.fit_transform(X_full), y_full)
    p_next_raw = mlp_full.predict_proba(sc_full.transform(X_next))[:, 1]
    q_next_norm = _normalizar_suma_exacta_logit(p_next_raw, k_objetivo)
    p_next_cal = (1.0 - alpha_final) * p0 + alpha_final * q_next_norm

    return {
        "oos_y": oos_y,
        "oos_norm": oos_norm,
        "brier_azar": round(brier_azar, 5),
        "brier_raw_oos": round(brier_raw, 5),
        "brier_norm_oos": round(brier_norm, 5),
        "brier_cal_oos": round(brier_cal, 5),
        "delta_cal_vs_azar": round(brier_cal - brier_azar, 5),
        "alpha_shrinkage": round(alpha_final, 4),
        "calibracion_contraida_a_uniforme": bool(alpha_final == 0.0),
        "n_sorteos_entrenamiento_full": int(n_rows),
        "n_sorteos_oos": int(oos_y.shape[0]),
        "n_sorteos_oos_calibrado": n_oos_cal,
        "p_next_raw": p_next_raw,
        "q_next_norm": q_next_norm,
        "p_next_cal": p_next_cal,
    }


def _backtest_pagos_oos(
    juego: str,
    y_bal_oos: np.ndarray,
    q_bal_oos: np.ndarray,
    y_sb_oos: np.ndarray,
    q_sb_oos: np.ndarray,
) -> dict:
    """Evalúa aciertos reales en TODAS las categorías de pago (0+SB y 1+SB incluidos)."""
    n_oos = int(y_bal_oos.shape[0])
    costo_unit = COSTO_JUEGO_COP[juego]
    costo_total = n_oos * costo_unit
    premio_total = 0
    hits_pagos = 0
    conteo_cat: dict[str, int] = {}

    for i in range(n_oos):
        pred_5 = set((np.argsort(q_bal_oos[i])[::-1][:5] + 1).tolist())
        real_5 = set((np.where(y_bal_oos[i] == 1)[0] + 1).tolist())
        pred_sb = int(np.argmax(q_sb_oos[i]) + 1)
        real_sb = int(np.argmax(y_sb_oos[i]) + 1)

        ac_b = len(pred_5 & real_5)
        ac_sb = pred_sb == real_sb
        cat, nivel, premio = clasificar_premio(ac_b, ac_sb, juego)
        if nivel > 0:
            hits_pagos += 1
            premio_total += premio
            conteo_cat[cat] = conteo_cat.get(cat, 0) + 1

    azar_ref = esperado_azar_por_boleto(juego, incluir_premio_mayor=False)
    roi_pct = ((premio_total - costo_total) / float(costo_total)) * 100.0 if costo_total else 0.0
    return {
        "sorteos_evaluados_oos": n_oos,
        "costo_unitario_cop": costo_unit,
        "costo_total_cop": costo_total,
        "premio_total_ref_cop": premio_total,
        "balance_cop": premio_total - costo_total,
        "roi_oos_pct": round(roi_pct, 2),
        "hits_con_premio": hits_pagos,
        "tasa_hits_pagos_pct": round((hits_pagos / float(n_oos)) * 100.0, 2) if n_oos else 0.0,
        "conteo_categorias": conteo_cat,
        "referencia_azar_exacto": azar_ref,
    }


def entrenar_y_evaluar_mlp(juego: str) -> dict:
    sorteos, sbs, cols_usadas, ultimo_sorteo, ultima_fecha = _cargar_sorteos_y_sb(juego)
    n_total = len(sorteos)
    ini_train = 55
    n_rows = n_total - ini_train
    n_oos_target = min(300, max(100, int(n_rows * 0.28)))
    seed = 42 if juego.lower() == "baloto" else 99
    print(f"-> Entrenando [{juego}] ({n_total} sorteos, OOS~{n_oos_target})...", flush=True)

    # Instancia A: Balotas (01..43, K=5 -> suma 500%)
    Xb_all, yb_all, Xb_next = _construir_series_balotas(sorteos, ini_train)
    ev_b = _evaluar_cabezal_wf(
        Xb_all, yb_all, Xb_next,
        universo=43, k_objetivo=5, hidden=(32, 16), alpha_l2=1.0,
        max_iter=100, seed=seed, n_oos_target=n_oos_target, bloque=75,
    )

    ac_t5, ac_t10 = [], []
    for i in range(ev_b["n_sorteos_oos"]):
        rk = np.argsort(ev_b["oos_norm"][i])[::-1] + 1
        reales = set((np.where(ev_b["oos_y"][i] == 1)[0] + 1).tolist())
        ac_t5.append(len(set(rk[:5]) & reales))
        ac_t10.append(len(set(rk[:10]) & reales))

    # Instancia B: Superbalota (01..16, K=1 -> suma 100%)
    Xs_all, ys_all, Xs_next = _construir_series_sb(sbs, ini_train)
    ev_s = _evaluar_cabezal_wf(
        Xs_all, ys_all, Xs_next,
        universo=16, k_objetivo=1, hidden=(16, 8), alpha_l2=1.0,
        max_iter=120, seed=seed + 7, n_oos_target=n_oos_target, bloque=75,
    )

    ac_sb_t1, ac_sb_t3 = [], []
    for i in range(ev_s["n_sorteos_oos"]):
        rk_sb = np.argsort(ev_s["oos_norm"][i])[::-1] + 1
        real_sb = int(np.argmax(ev_s["oos_y"][i]) + 1)
        ac_sb_t1.append(1 if real_sb == rk_sb[0] else 0)
        ac_sb_t3.append(1 if real_sb in rk_sb[:3] else 0)

    backtest_pagos = _backtest_pagos_oos(
        juego, ev_b["oos_y"], ev_b["oos_norm"], ev_s["oos_y"], ev_s["oos_norm"]
    )

    probs_b_cal = {str(b): round(float(ev_b["p_next_cal"][b - 1]) * 100.0, 4) for b in range(1, 44)}
    probs_b_norm = {str(b): round(float(ev_b["q_next_norm"][b - 1]) * 100.0, 4) for b in range(1, 44)}
    probs_b_raw = {str(b): round(float(ev_b["p_next_raw"][b - 1]) * 100.0, 4) for b in range(1, 44)}

    probs_s_cal = {str(s): round(float(ev_s["p_next_cal"][s - 1]) * 100.0, 4) for s in range(1, 17)}
    probs_s_norm = {str(s): round(float(ev_s["q_next_norm"][s - 1]) * 100.0, 4) for s in range(1, 17)}
    probs_s_raw = {str(s): round(float(ev_s["p_next_raw"][s - 1]) * 100.0, 4) for s in range(1, 17)}

    top10_norm = [int(x) for x in (np.argsort(ev_b["q_next_norm"])[::-1] + 1)[:10]]
    top4_sb_norm = [int(x) for x in (np.argsort(ev_s["q_next_norm"])[::-1] + 1)[:4]]

    return {
        "columnas_auditadas": cols_usadas,
        "ultimo_sorteo_base": ultimo_sorteo,
        "ultima_fecha_base": ultima_fecha,
        "n_sorteos_historico": n_total,
        "ini_train_idx": ini_train,
        "gap_convencion": "0-based (0 = salio en el ultimo sorteo)",
        # Claves compatibles con el pipeline existente (ahora calibradas OOS)
        "brier_score": round(ev_b["brier_cal_oos"], 5),
        "brier_raw_oos": ev_b["brier_raw_oos"],
        "brier_norm_oos": ev_b["brier_norm_oos"],
        "brier_azar": ev_b["brier_azar"],
        "delta_brier_cal_vs_azar": ev_b["delta_cal_vs_azar"],
        "alpha_shrinkage_balotas": ev_b["alpha_shrinkage"],
        "balotas_contraida_a_uniforme": ev_b["calibracion_contraida_a_uniforme"],
        "n_sorteos_oos": ev_b["n_sorteos_oos"],
        "n_sorteos_oos_calibrado": ev_b["n_sorteos_oos_calibrado"],
        "suma_prob_balotas_pct": round(sum(probs_b_cal.values()), 2),
        "top5_aciertos_wf": round(float(np.mean(ac_t5)), 4),
        "top5_azar": round(5.0 * 5.0 / 43.0, 4),
        "top10_aciertos_wf": round(float(np.mean(ac_t10)), 4),
        "top10_azar": round(10.0 * 5.0 / 43.0, 4),
        "top10_prediccion": top10_norm,
        "probabilidades_balotas_pct": probs_b_cal,
        "probabilidades_balotas_norm_pct": probs_b_norm,
        "probabilidades_balotas_raw_pct": probs_b_raw,
        # Superbalota independiente (01..16, suma 100%)
        "sb_brier_score": round(ev_s["brier_cal_oos"], 5),
        "sb_brier_raw_oos": ev_s["brier_raw_oos"],
        "sb_brier_norm_oos": ev_s["brier_norm_oos"],
        "sb_brier_azar": ev_s["brier_azar"],
        "sb_delta_brier_cal_vs_azar": ev_s["delta_cal_vs_azar"],
        "alpha_shrinkage_sb": ev_s["alpha_shrinkage"],
        "sb_contraida_a_uniforme": ev_s["calibracion_contraida_a_uniforme"],
        "suma_prob_sb_pct": round(sum(probs_s_cal.values()), 2),
        "sb_top1_acierto_wf_pct": round(float(np.mean(ac_sb_t1)) * 100.0, 2),
        "sb_top3_acierto_wf_pct": round(float(np.mean(ac_sb_t3)) * 100.0, 2),
        "sb_top3_azar_pct": round((3.0 / 16.0) * 100.0, 2),
        "sb_top4_prediccion": top4_sb_norm,
        "probabilidades_sb_pct": probs_s_cal,
        "probabilidades_sb_norm_pct": probs_s_norm,
        "probabilidades_sb_raw_pct": probs_s_raw,
        "backtest_pagos_oos": backtest_pagos,
    }


def ejecutar_auditoria_mlp() -> dict:
    bal = entrenar_y_evaluar_mlp("Baloto")
    rev = entrenar_y_evaluar_mlp("Revancha")
    resultado = {
        "modelo": "Red Neuronal 4 Instancias Independientes Calibradas (Balotas 32x16 + SB 16x8)",
        "fecha_ejecucion": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ultimo_sorteo_base": bal["ultimo_sorteo_base"],
        "ultima_fecha_base": bal["ultima_fecha_base"],
        "n_sorteos_historico": bal["n_sorteos_historico"],
        "instancias_modeladas": [
            "1. Baloto Superbalota (01-16, suma exacta 100%)",
            "2. Revancha Superbalota (01-16, suma exacta 100%)",
            "3. Baloto Balotas (01-43, suma exacta 500%)",
            "4. Revancha Balotas (01-43, suma exacta 500%)",
        ],
        "juegos": {
            "Baloto": bal,
            "Revancha": rev,
        },
    }
    out_path = Path("docs/diagnostico_mlp.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    return resultado


if __name__ == "__main__":
    res = ejecutar_auditoria_mlp()
    print(f"OK: guardado docs/diagnostico_mlp.json | base #{res['ultimo_sorteo_base']} ({res['ultima_fecha_base']})")
    for j, d in res["juegos"].items():
        bp = d["backtest_pagos_oos"]
        print(
            f"\n[{j}] Hist={d['n_sorteos_historico']} | OOS={d['n_sorteos_oos']}s (cal={d['n_sorteos_oos_calibrado']}s)"
        )
        print(
            f"  Balotas (01-43): suma={d['suma_prob_balotas_pct']:.2f}% | "
            f"BrierRaw={d['brier_raw_oos']:.5f} -> Norm={d['brier_norm_oos']:.5f} -> Cal={d['brier_score']:.5f} "
            f"(azar={d['brier_azar']:.5f}, alpha*={d['alpha_shrinkage_balotas']:.4f}) | Top10={d['top10_prediccion'][:5]}"
        )
        print(
            f"  SB      (01-16): suma={d['suma_prob_sb_pct']:.2f}% | "
            f"BrierRaw={d['sb_brier_raw_oos']:.5f} -> Norm={d['sb_brier_norm_oos']:.5f} -> Cal={d['sb_brier_score']:.5f} "
            f"(azar={d['sb_brier_azar']:.5f}, alpha*={d['alpha_shrinkage_sb']:.4f}) | Top3={d['sb_top4_prediccion'][:3]} "
            f"(T3={d['sb_top3_acierto_wf_pct']}%)"
        )
        print(
            f"  Pagos OOS ({bp['sorteos_evaluados_oos']}s): Hits={bp['hits_con_premio']} ({bp['tasa_hits_pagos_pct']}%) "
            f"vs Azar={bp['referencia_azar_exacto']['tasa_hits_pagos_pct']}% | "
            f"ROI={bp['roi_oos_pct']}% vs Azar={bp['referencia_azar_exacto']['roi_esperado_pct']}% | "
            f"Cats={bp['conteo_categorias']}"
        )
