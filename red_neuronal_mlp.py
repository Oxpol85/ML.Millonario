import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def _cargar_sorteos_csv(juego: str) -> list[set[int]]:
    """Extrae cronológicamente las 5 balotas ganadoras de Baloto o Revancha desde data/historico_baloto.csv."""
    archivo = Path("data/historico_baloto.csv")
    if not archivo.exists():
        csvs = sorted(Path("data").glob("*.csv"))
        if not csvs:
            raise FileNotFoundError("No se encontró data/historico_baloto.csv")
        archivo = csvs[0]

    df = pd.read_csv(archivo, sep=None, engine="python")

    # Ordenar cronológicamente por columna de sorteo si existe
    cols_sorteo = [c for c in df.columns if "sorteo" in c.lower() and pd.api.types.is_numeric_dtype(df[c])]
    if cols_sorteo:
        df = df.sort_values(cols_sorteo[0], ascending=True).reset_index(drop=True)

    # Caso 1: Columna categórica de modalidad
    cols_mod = [c for c in df.columns if any(k in c.lower() for k in ("juego", "modalidad", "tipo"))]
    for cm in cols_mod:
        vals = df[cm].astype(str).str.lower()
        if vals.str.contains("revancha").any():
            filtro = vals.str.contains("revancha") if juego.lower() == "revancha" else ~vals.str.contains("revancha")
            df = df[filtro].reset_index(drop=True)
            break

    # Detectar columnas numéricas de balotas principales (rango 1..43)
    cols_balotas = []
    for col in df.columns:
        if any(ex in col.lower() for ex in ("sorteo", "pos", "ano", "year", "mes", "dia", "sb", "super")):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            c_min, c_max = df[col].min(), df[col].max()
            if 1 <= c_min and 35 <= c_max <= 43:
                cols_balotas.append(col)

    if juego.lower() == "revancha":
        rev_cols = [c for c in cols_balotas if re.match(r"^(r\d|rev)", c.lower())]
        if len(rev_cols) >= 5:
            cols_seleccionadas = rev_cols[:5]
        elif len(cols_balotas) >= 10:
            cols_seleccionadas = cols_balotas[5:10]
        else:
            cols_seleccionadas = cols_balotas[:5]
    else:
        bal_cols = [c for c in cols_balotas if re.match(r"^(b\d|bal)", c.lower())]
        cols_seleccionadas = bal_cols[:5] if len(bal_cols) >= 5 else cols_balotas[:5]

    if len(cols_seleccionadas) < 5:
        raise ValueError(f"No se detectaron 5 columnas válidas para {juego} en {archivo.name}")

    sorteos = []
    for _, row in df[cols_seleccionadas].dropna().iterrows():
        sorteos.append({int(row[c]) for c in cols_seleccionadas})
    return sorteos


def _construir_matriz_caracteristicas(
    sorteos: list[set[int]],
    inicio_idx: int,
    fin_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Construye el dataset supervisado (X, y) para las 43 balotas en el rango histórico."""
    X_rows = []
    y_rows = []
    for t in range(inicio_idx, fin_idx):
        w15 = sorteos[t - 15:t]
        w40 = sorteos[t - 40:t]
        ganadoras_t = sorteos[t]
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
            y_rows.append(1 if b in ganadoras_t else 0)

    return np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.int32)


def entrenar_y_evaluar_mlp(juego: str) -> dict:
    """Entrena MLPClassifier(32, 16) con regularización L2 y validación Walk-Forward."""
    sorteos = _cargar_sorteos_csv(juego)
    n_total = len(sorteos)
    ventana_wf = 40
    inicio_entrenamiento = max(45, n_total - 280)
    corte_wf = n_total - ventana_wf

    X_train, y_train = _construir_matriz_caracteristicas(sorteos, inicio_entrenamiento, corte_wf)
    X_test, y_test = _construir_matriz_caracteristicas(sorteos, corte_wf, n_total)

    scaler_wf = StandardScaler()
    X_train_s = scaler_wf.fit_transform(X_train)
    X_test_s = scaler_wf.transform(X_test)

    mlp_wf = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        alpha=0.05,
        learning_rate_init=0.002,
        max_iter=250,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
    )
    mlp_wf.fit(X_train_s, y_train)
    probs_wf = mlp_wf.predict_proba(X_test_s)[:, 1]
    brier_mlp = float(brier_score_loss(y_test, probs_wf))

    aciertos_t5 = []
    aciertos_t10 = []
    for i in range(ventana_wf):
        p_sorteo = probs_wf[i * 43:(i + 1) * 43]
        ranking_b = np.argsort(p_sorteo)[::-1] + 1
        reales = sorteos[corte_wf + i]
        aciertos_t5.append(len(set(ranking_b[:5]) & reales))
        aciertos_t10.append(len(set(ranking_b[:10]) & reales))

    X_full, y_full = _construir_matriz_caracteristicas(sorteos, inicio_entrenamiento, n_total)
    scaler_full = StandardScaler()
    X_full_s = scaler_full.fit_transform(X_full)

    mlp_full = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        alpha=0.05,
        learning_rate_init=0.002,
        max_iter=250,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
    )
    mlp_full.fit(X_full_s, y_full)

    w15_now = sorteos[n_total - 15:n_total]
    w40_now = sorteos[n_total - 40:n_total]
    X_next = []
    for b in range(1, 44):
        f15 = sum(1 for s in w15_now if b in s) / 15.0
        f40 = sum(1 for s in w40_now if b in s) / 40.0
        gap = 50
        for back in range(1, min(n_total, 50) + 1):
            if b in sorteos[n_total - back]:
                gap = back
                break
        f_hist = sum(1 for s in sorteos if b in s) / float(n_total)
        X_next.append([f15, f40, gap / 50.0, f_hist, float(b % 2), 1.0 if b > 31 else 0.0, b / 43.0])

    probs_next = mlp_full.predict_proba(scaler_full.transform(np.array(X_next, dtype=np.float32)))[:, 1]
    orden_next = np.argsort(probs_next)[::-1] + 1
    top10_next = [int(x) for x in orden_next[:10]]
    probs_dict = {int(b): round(float(probs_next[b - 1]) * 100, 2) for b in orden_next[:10]}

    return {
        "arquitectura": "MLPClassifier(32, 16) + L2(0.05)",
        "muestra_sorteos": n_total,
        "brier_score": round(brier_mlp, 4),
        "top5_aciertos_wf": round(float(np.mean(aciertos_t5)), 4),
        "top5_azar": round(5.0 * 5.0 / 43.0, 4),
        "top10_aciertos_wf": round(float(np.mean(aciertos_t10)), 4),
        "top10_azar": round(10.0 * 5.0 / 43.0, 4),
        "top10_prediccion": top10_next,
        "probabilidades_top10_pct": probs_dict,
    }


def ejecutar_auditoria_mlp() -> dict:
    resultado = {
        "modelo": "Red Neuronal Perceptrón Multicapa (32,16)",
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
            f"🧠 [{j}] MLP Brier: {d['brier_score']} | "
            f"Top-10 WF: {d['top10_aciertos_wf']} (Azar: {d['top10_azar']}) | "
            f"Top-5 Neuronal: {d['top10_prediccion'][:5]}"
        )
