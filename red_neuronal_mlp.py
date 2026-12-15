import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def _cargar_sorteos_y_sb(juego: str) -> tuple[list[set[int]], list[int], list[str]]:
    """Separa estrictamente las 5 balotas y la Superbalota de Baloto o Revancha."""
    archivo = Path("data/historico_baloto.csv")
    df = pd.read_csv(archivo, sep=None, engine="python")

    cols_sorteo = [c for c in df.columns if "sorteo" in c.lower() and pd.api.types.is_numeric_dtype(df[c])]
    if cols_sorteo:
        df = df.sort_values(cols_sorteo[0], ascending=True).reset_index(drop=True)

    es_rev = juego.lower() == "revancha"
    num_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not any(k in c.lower() for k in ("sorteo", "pos", "ano", "year", "mes", "dia"))
    ]

    # Clasificar columnas de balotas (max 35..43) y superbalotas (max 15..16)
    bal_all = [c for c in num_cols if 1 <= df[c].min() and 35 <= df[c].max() <= 43]
    sb_all = [c for c in num_cols if 1 <= df[c].min() and 14 <= df[c].max() <= 16]

    if es_rev:
        bal_cols = [c for c in bal_all if re.search(r"(^r\d|rev)", c.lower())]
        sb_cols = [c for c in sb_all if re.search(r"(^rsb|rev)", c.lower())]
        if len(bal_cols) < 5 and len(bal_all) >= 10:
            bal_cols = bal_all[5:10]
        if not sb_cols and len(sb_all) >= 2:
            sb_cols = [sb_all[1]]
    else:
        bal_cols = [c for c in bal_all if not re.search(r"(^r\d|rev)", c.lower())]
        sb_cols = [c for c in sb_all if not re.search(r"(^rsb|rev)", c.lower())]
        if len(bal_cols) < 5 and len(bal_all) >= 5:
            bal_cols = bal_all[:5]
        if not sb_cols and sb_all:
            sb_cols = [sb_all[0]]

    bal_cols = bal_cols[:5]
    sb_col = sb_cols[0]

    sub = df[bal_cols + [sb_col]].dropna().reset_index(drop=True)
    sorteos = [{int(row[c]) for c in bal_cols} for _, row in sub.iterrows()]
    sbs = [int(row[sb_col]) for _, row in sub.iterrows()]
    return sorteos, sbs, bal_cols + [sb_col]


def _matriz_balotas(sorteos: list[set[int]], ini: int, fin: int) -> tuple[np.ndarray, np.ndarray]:
    X_rows, y_rows = [], []
    for t in range(ini, fin):
        w15 = sorteos[t - 15:t]
        w40 = sorteos[t - 40:t]
        gan = sorteos[t]
        for b in range(1, 44):
            f15 = sum(1 for s in w15 if b in s) / 15.0
            f40 = sum(1 for s in w40 if b in s) / 40.0
            gap = 50
            for back in range(1, min(t, 50) + 1):
                if b in sorteos[t - back]:
                    gap = back
                    break
            f_hist = sum(1 for s in sorteos[:t] if b in s) / float(t)
            X_rows.append([f15, f40, gap / 50.0, f_hist, float(b % 2), 1.0 if b > 31 else 0.0, b / 43.0])
            y_rows.append(1 if b in gan else 0)
    return np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.int32)


def _matriz_sb(sbs: list[int], ini: int, fin: int) -> tuple[np.ndarray, np.ndarray]:
    X_rows, y_rows = [], []
    for t in range(ini, fin):
        w20 = sbs[t - 20:t]
        w50 = sbs[t - 50:t]
        real_sb = sbs[t]
        for sb in range(1, 17):
            f20 = sum(1 for x in w20 if x == sb) / 20.0
            f50 = sum(1 for x in w50 if x == sb) / 50.0
            gap = 35
            for back in range(1, min(t, 35) + 1):
                if sbs[t - back] == sb:
                    gap = back
                    break
            f_hist = sum(1 for x in sbs[:t] if x == sb) / float(t)
            X_rows.append([f20, f50, gap / 35.0, f_hist, float(sb % 2), sb / 16.0])
            y_rows.append(1 if sb == real_sb else 0)
    return np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.int32)


def entrenar_y_evaluar_mlp(juego: str) -> dict:
    sorteos, sbs, cols_usadas = _cargar_sorteos_y_sb(juego)
    n_total = len(sorteos)
    ventana_wf = 40
    ini_train = max(55, n_total - 300)
    corte_wf = n_total - ventana_wf
    seed = 42 if juego.lower() == "baloto" else 99

    # 1. Red Neuronal Balotas (01..43)
    X_tr, y_tr = _matriz_balotas(sorteos, ini_train, corte_wf)
    X_te, y_te = _matriz_balotas(sorteos, corte_wf, n_total)
    sc_wf = StandardScaler()
    mlp_wf = MLPClassifier(
        hidden_layer_sizes=(32, 16), activation="relu", alpha=0.06,
        learning_rate_init=0.002, max_iter=250, early_stopping=True, random_state=seed,
    )
    mlp_wf.fit(sc_wf.fit_transform(X_tr), y_tr)
    probs_wf = mlp_wf.predict_proba(sc_wf.transform(X_te))[:, 1]
    brier_mlp = float(brier_score_loss(y_te, probs_wf))

    ac_t5, ac_t10 = [], []
    for i in range(ventana_wf):
        p_s = probs_wf[i * 43:(i + 1) * 43]
        rk = np.argsort(p_s)[::-1] + 1
        reales = sorteos[corte_wf + i]
        ac_t5.append(len(set(rk[:5]) & reales))
        ac_t10.append(len(set(rk[:10]) & reales))

    X_full, y_full = _matriz_balotas(sorteos, ini_train, n_total)
    sc_full = StandardScaler()
    mlp_full = MLPClassifier(
        hidden_layer_sizes=(32, 16), activation="relu", alpha=0.06,
        learning_rate_init=0.002, max_iter=250, early_stopping=True, random_state=seed,
    )
    mlp_full.fit(sc_full.fit_transform(X_full), y_full)

    w15_n, w40_n = sorteos[n_total - 15:n_total], sorteos[n_total - 40:n_total]
    X_next = []
    for b in range(1, 44):
        f15 = sum(1 for s in w15_n if b in s) / 15.0
        f40 = sum(1 for s in w40_n if b in s) / 40.0
        gap = next((bk for bk in range(1, min(n_total, 50) + 1) if b in sorteos[n_total - bk]), 50)
        f_hist = sum(1 for s in sorteos if b in s) / float(n_total)
        X_next.append([f15, f40, gap / 50.0, f_hist, float(b % 2), 1.0 if b > 31 else 0.0, b / 43.0])

    probs_next = mlp_full.predict_proba(sc_full.transform(np.array(X_next, dtype=np.float32)))[:, 1]
    orden_next = np.argsort(probs_next)[::-1] + 1
    top10_next = [int(x) for x in orden_next[:10]]
    probs_todas = {str(b): round(float(probs_next[b - 1]) * 100, 2) for b in range(1, 44)}

    # 2. Red Neuronal Superbalota (01..16)
    Xs_tr, ys_tr = _matriz_sb(sbs, ini_train, corte_wf)
    Xs_te, ys_te = _matriz_sb(sbs, corte_wf, n_total)
    scs_wf = StandardScaler()
    mlps_wf = MLPClassifier(
        hidden_layer_sizes=(16, 8), activation="relu", alpha=0.08,
        learning_rate_init=0.002, max_iter=250, early_stopping=True, random_state=seed,
    )
    mlps_wf.fit(scs_wf.fit_transform(Xs_tr), ys_tr)
    probs_sb_wf = mlps_wf.predict_proba(scs_wf.transform(Xs_te))[:, 1]
    ac_sb_t3 = []
    for i in range(ventana_wf):
        ps_i = probs_sb_wf[i * 16:(i + 1) * 16]
        rk_sb = np.argsort(ps_i)[::-1] + 1
        ac_sb_t3.append(1 if sbs[corte_wf + i] in rk_sb[:3] else 0)

    Xs_full, ys_full = _matriz_sb(sbs, ini_train, n_total)
    scs_full = StandardScaler()
    mlps_full = MLPClassifier(
        hidden_layer_sizes=(16, 8), activation="relu", alpha=0.08,
        learning_rate_init=0.002, max_iter=250, early_stopping=True, random_state=seed,
    )
    mlps_full.fit(scs_full.fit_transform(Xs_full), ys_full)

    w20_s, w50_s = sbs[n_total - 20:n_total], sbs[n_total - 50:n_total]
    Xs_next = []
    for sb in range(1, 17):
        f20 = sum(1 for x in w20_s if x == sb) / 20.0
        f50 = sum(1 for x in w50_s if x == sb) / 50.0
        gap_s = next((bk for bk in range(1, min(n_total, 35) + 1) if sbs[n_total - bk] == sb), 35)
        f_h = sum(1 for x in sbs if x == sb) / float(n_total)
        Xs_next.append([f20, f50, gap_s / 35.0, f_h, float(sb % 2), sb / 16.0])

    probs_sb_next = mlps_full.predict_proba(scs_full.transform(np.array(Xs_next, dtype=np.float32)))[:, 1]
    orden_sb = np.argsort(probs_sb_next)[::-1] + 1
    top4_sb = [int(x) for x in orden_sb[:4]]
    probs_sb_todas = {str(sb): round(float(probs_sb_next[sb - 1]) * 100, 2) for sb in range(1, 17)}

    return {
        "columnas_auditadas": cols_usadas,
        "brier_score": round(brier_mlp, 4),
        "top5_aciertos_wf": round(float(np.mean(ac_t5)), 4),
        "top10_aciertos_wf": round(float(np.mean(ac_t10)), 4),
        "top10_azar": round(10.0 * 5.0 / 43.0, 4),
        "top10_prediccion": top10_next,
        "probabilidades_balotas_pct": probs_todas,
        "sb_top3_acierto_wf_pct": round(float(np.mean(ac_sb_t3)) * 100, 1),
        "sb_top4_prediccion": top4_sb,
        "probabilidades_sb_pct": probs_sb_todas,
    }


def ejecutar_auditoria_mlp() -> dict:
    resultado = {
        "modelo": "Red Neuronal Dual (Balotas 32x16 + Superbalota 16x8)",
        "juegos": {
            "Baloto": entrenar_y_evaluar_mlp("Baloto"),
            "Revancha": entrenar_y_evaluar_mlp("Revancha"),
        },
    }
    out_path = Path("docs/diagnostico_mlp.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    return resultado


if __name__ == "__main__":
    res = ejecutar_auditoria_mlp()
    for j, d in res["juegos"].items():
        print(
            f"🧠 [{j}] Cols: {d['columnas_auditadas']} | Brier: {d['brier_score']} | "
            f"Top-10 WF: {d['top10_aciertos_wf']} | Top-5 MLP: {d['top10_prediccion'][:5]} | "
            f"SB MLP Top-3: {d['sb_top4_prediccion'][:3]} (Acierto SB T3: {d['sb_top3_acierto_wf_pct']}%)"
        )
