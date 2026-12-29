import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

CSV_PATH = Path("data/historico_baloto.csv")
DIAG_ML_PATH = Path("reports/diagnostico_ml.json")
OUT_PATH = Path("docs/comparativa_rf_mlp.json")

MAPA_DIAS_ES = {
    "lunes": 0,
    "martes": 1,
    "miercoles": 2,
    "miércoles": 2,
    "jueves": 3,
    "viernes": 4,
    "sabado": 5,
    "sábado": 5,
    "domingo": 6,
}


def calibracion_shrinkage_brier(probs_raw: np.ndarray, y_true: np.ndarray, p0: float) -> float:
    """Factor alpha* en [0, 1] que minimiza el Brier Score contrayendo hacia p0."""
    diff = probs_raw - p0
    denom = float(np.dot(diff, diff))
    if denom < 1e-10:
        return 0.0
    alpha = float(np.dot(diff, y_true - p0) / denom)
    return float(np.clip(alpha, 0.0, 1.0))


def _resolver_fecha_objetivo(ultima_fecha: pd.Timestamp) -> pd.Timestamp:
    """Calcula la fecha del próximo sorteo objetivo usando diagnostico_ml.json si existe."""
    if DIAG_ML_PATH.exists():
        try:
            rep = json.loads(DIAG_ML_PATH.read_text(encoding="utf-8"))
            dia_txt = str(rep.get("proximo_dia_objetivo", "")).strip().lower()
            if dia_txt in MAPA_DIAS_ES:
                target_wd = MAPA_DIAS_ES[dia_txt]
                delta = (target_wd - ultima_fecha.day_of_week) % 7
                if delta == 0:
                    delta = 7
                return ultima_fecha + pd.Timedelta(days=int(delta))
        except Exception:
            pass
    return ultima_fecha + pd.Timedelta(days=3)


def _stats_sorteo_previo(prev_row: np.ndarray, k_por_sorteo: int) -> list[float]:
    """Estadísticas del sorteo t-1 (inspiradas en lottery.py pero con lag estricto)."""
    if k_por_sorteo > 1:
        vals = prev_row.astype(float)
        mn = float(np.min(vals))
        mx = float(np.max(vals))
        return [
            float(np.sum(vals)),
            float(np.mean(vals)),
            mn,
            mx,
            mx - mn,
            float(np.std(vals)),
            float(np.median(vals)),
        ]
    v = float(prev_row[0])
    return [v, float(int(v) % 2)]


def _construir_tensor_estricto(
    mat_sorteos: np.ndarray,
    fechas: pd.Series,
    universo: int,
    k_por_sorteo: int,
    inicio: int = 60,
    next_fecha: pd.Timestamp | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Construye (X, y, t_arr, X_next, nombres_features) usando únicamente información < t
    (excepto día/mes/año del sorteo t, conocidos antes del sorteo).
    """
    t_len = mat_sorteos.shape[0]
    bin_mat = np.zeros((t_len, universo), dtype=float)
    for t in range(t_len):
        for num in mat_sorteos[t]:
            if 1 <= num <= universo:
                bin_mat[t, int(num) - 1] = 1.0

    umbral_alta = 31 if universo > 31 else (universo // 2)
    b_vals = np.arange(1, universo + 1, dtype=float)
    b_par = (b_vals % 2.0).astype(float)
    b_alta = (b_vals > umbral_alta).astype(float)
    b_norm = b_vals / float(universo)

    if k_por_sorteo > 1:
        nombres_ctx = [
            "prev_suma", "prev_media", "prev_min",
            "prev_max", "prev_rango", "prev_std", "prev_mediana",
        ]
    else:
        nombres_ctx = ["prev_sb", "prev_sb_par"]

    nombres_features = [
        "gap_cap60", "f10", "f30", "f60", "f_hist",
        "vel_1_deriv", "acel_2_deriv", "paridad", "zona_alta", "b_norm",
        *nombres_ctx,
        "dia_semana", "mes", "anio",
    ]

    gaps = np.zeros(universo, dtype=float)
    for t in range(inicio):
        gaps = np.where(bin_mat[t] > 0.5, 1.0, gaps + 1.0)
    cum_hits = bin_mat[:inicio].sum(axis=0)

    x_blocks = []
    y_blocks = []
    t_blocks = []

    for t in range(inicio, t_len):
        f10 = bin_mat[t - 10:t].mean(axis=0)
        f30 = bin_mat[t - 30:t].mean(axis=0)
        f60 = bin_mat[t - 60:t].mean(axis=0)
        f10_prev = bin_mat[t - 20:t - 10].mean(axis=0)
        f30_prev = bin_mat[t - 40:t - 10].mean(axis=0)
        vel_1 = f10 - f30
        acel_2 = vel_1 - (f10_prev - f30_prev)
        f_hist = cum_hits / float(t)
        gap_feat = np.minimum(gaps, 60.0)

        ctx = _stats_sorteo_previo(mat_sorteos[t - 1], k_por_sorteo)
        dt = fechas.iloc[t]
        cal = [float(dt.day_of_week), float(dt.month), float(dt.year)]
        rep_ctx = np.tile(np.array(ctx + cal, dtype=np.float32), (universo, 1))

        bloque_b = np.column_stack([
            gap_feat, f10, f30, f60, f_hist,
            vel_1, acel_2, b_par, b_alta, b_norm,
        ]).astype(np.float32)

        x_blocks.append(np.hstack([bloque_b, rep_ctx]))
        y_blocks.append(bin_mat[t].astype(np.int32))
        t_blocks.append(np.full(universo, t, dtype=np.int32))

        gaps = np.where(bin_mat[t] > 0.5, 1.0, gaps + 1.0)
        cum_hits = cum_hits + bin_mat[t]

    # Vector para el próximo sorteo objetivo (t = t_len)
    f10_n = bin_mat[-10:].mean(axis=0)
    f30_n = bin_mat[-30:].mean(axis=0)
    f60_n = bin_mat[-60:].mean(axis=0)
    f10_pn = bin_mat[-20:-10].mean(axis=0)
    f30_pn = bin_mat[-40:-10].mean(axis=0)
    vel_n = f10_n - f30_n
    acel_n = vel_n - (f10_pn - f30_pn)
    f_hist_n = cum_hits / float(t_len)
    gap_n = np.minimum(gaps, 60.0)

    dt_next = next_fecha if next_fecha is not None else _resolver_fecha_objetivo(fechas.iloc[-1])
    ctx_n = _stats_sorteo_previo(mat_sorteos[-1], k_por_sorteo)
    cal_n = [float(dt_next.day_of_week), float(dt_next.month), float(dt_next.year)]
    rep_ctx_n = np.tile(np.array(ctx_n + cal_n, dtype=np.float32), (universo, 1))

    bloque_bn = np.column_stack([
        gap_n, f10_n, f30_n, f60_n, f_hist_n,
        vel_n, acel_n, b_par, b_alta, b_norm,
    ]).astype(np.float32)
    x_next = np.hstack([bloque_bn, rep_ctx_n])

    return (
        np.vstack(x_blocks),
        np.concatenate(y_blocks),
        np.concatenate(t_blocks),
        x_next,
        nombres_features,
    )


def _metricas(
    probs_raw: np.ndarray,
    probs_cal: np.ndarray,
    y_true: np.ndarray,
    universo: int,
    k_por_sorteo: int,
    p0: float,
) -> dict:
    brier_base = p0 * (1.0 - p0)
    brier_raw = float(np.mean((probs_raw - y_true) ** 2))
    brier_cal = float(np.mean((probs_cal - y_true) ** 2))
    ll_raw = float(log_loss(y_true, np.clip(probs_raw, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
    ll_cal = float(log_loss(y_true, np.clip(probs_cal, 1e-6, 1.0 - 1e-6), labels=[0, 1]))

    p_mat = probs_raw.reshape(-1, universo)
    y_mat = y_true.reshape(-1, universo)
    orden = np.argsort(p_mat, axis=1)[:, ::-1]

    res = {
        "brier_azar": round(brier_base, 5),
        "brier_raw": round(brier_raw, 5),
        "brier_calibrado": round(brier_cal, 5),
        "delta_brier_cal_vs_azar": round(brier_cal - brier_base, 5),
        "logloss_raw": round(ll_raw, 5),
        "logloss_calibrado": round(ll_cal, 5),
    }

    if k_por_sorteo > 1:
        t5 = [int(y_mat[i, orden[i, :5]].sum()) for i in range(p_mat.shape[0])]
        t10 = [int(y_mat[i, orden[i, :10]].sum()) for i in range(p_mat.shape[0])]
        res["top5_wf"] = round(float(np.mean(t5)), 4)
        res["top5_azar"] = round(5.0 * k_por_sorteo / float(universo), 4)
        res["top10_wf"] = round(float(np.mean(t10)), 4)
        res["top10_azar"] = round(10.0 * k_por_sorteo / float(universo), 4)
    else:
        t1 = [int(y_mat[i, orden[i, :1]].sum()) for i in range(p_mat.shape[0])]
        t3 = [int(y_mat[i, orden[i, :3]].sum()) for i in range(p_mat.shape[0])]
        res["top1_pct"] = round(float(np.mean(t1)) * 100.0, 2)
        res["top1_azar_pct"] = round((1.0 / float(universo)) * 100.0, 2)
        res["top3_pct"] = round(float(np.mean(t3)) * 100.0, 2)
        res["top3_azar_pct"] = round((3.0 / float(universo)) * 100.0, 2)
    return res


def _evaluar_grupo(
    mat_sorteos: np.ndarray,
    fechas: pd.Series,
    universo: int,
    k_por_sorteo: int,
    seed: int,
    test_window: int | None = None,
    cal_window: int | None = None,
) -> dict:
    p0 = k_por_sorteo / float(universo)
    inicio = 60
    next_fecha = _resolver_fecha_objetivo(fechas.iloc[-1])

    x_all, y_all, t_arr, x_next, nombres_f = _construir_tensor_estricto(
        mat_sorteos, fechas, universo, k_por_sorteo, inicio=inicio, next_fecha=next_fecha
    )

    t_max = int(t_arr.max())
    total_disp = t_max - inicio + 1
    test_w = max(120, int(total_disp * 0.28)) if test_window is None else min(test_window, max(20, total_disp // 2))
    cal_w = max(100, int(total_disp * 0.20)) if cal_window is None else min(cal_window, max(40, total_disp // 3))

    corte_test = t_max - test_w + 1
    corte_cal = corte_test - cal_w

    m_tr_cal = t_arr < corte_cal
    m_cal = (t_arr >= corte_cal) & (t_arr < corte_test)
    m_tr_test = t_arr < corte_test
    m_test = t_arr >= corte_test

    def crear_modelos():
        rf = RandomForestClassifier(
            n_estimators=250,
            max_depth=5,
            min_samples_leaf=50 if universo == 43 else 40,
            max_features="sqrt",
            random_state=seed,
            n_jobs=-1,
        )
        mlp = MLPClassifier(
            hidden_layer_sizes=(32, 16) if universo == 43 else (16, 8),
            activation="relu",
            alpha=0.06 if universo == 43 else 0.08,
            learning_rate_init=0.002,
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=12,
            random_state=seed,
        )
        lr = LogisticRegression(alpha=20.0, max_iter=300)
        return {"RandomForest": rf, "MLP": mlp, "LogReg": lr}

    resultados_modelos = {}
    preds_test_cal = {}
    preds_test_raw = {}
    preds_next_cal = {}
    importancias_rf = []
    top_k = 10 if k_por_sorteo > 1 else 3

    for nombre in ("RandomForest", "MLP", "LogReg"):
        usa_scaler = nombre in ("MLP", "LogReg")

        # 1. Calibración alpha* strictly out-of-sample (antes de test)
        m1 = crear_modelos()[nombre]
        if usa_scaler:
            sc1 = StandardScaler()
            x_tr1 = sc1.fit_transform(x_all[m_tr_cal])
            x_c1 = sc1.transform(x_all[m_cal])
        else:
            x_tr1, x_c1 = x_all[m_tr_cal], x_all[m_cal]
        m1.fit(x_tr1, y_all[m_tr_cal])
        p_cal = m1.predict_proba(x_c1)[:, 1]
        alpha_opt = calibracion_shrinkage_brier(p_cal, y_all[m_cal], p0)

        # 2. Evaluación final Walk-Forward en test intocable
        m2 = crear_modelos()[nombre]
        if usa_scaler:
            sc2 = StandardScaler()
            x_tr2 = sc2.fit_transform(x_all[m_tr_test])
            x_te2 = sc2.transform(x_all[m_test])
        else:
            x_tr2, x_te2 = x_all[m_tr_test], x_all[m_test]
        m2.fit(x_tr2, y_all[m_tr_test])
        p_test_raw = m2.predict_proba(x_te2)[:, 1]
        p_test_cal = p0 + alpha_opt * (p_test_raw - p0)

        preds_test_raw[nombre] = p_test_raw
        preds_test_cal[nombre] = p_test_cal

        met = _metricas(p_test_raw, p_test_cal, y_all[m_test], universo, k_por_sorteo, p0)
        met["alpha_shrinkage"] = round(alpha_opt, 4)

        # 3. Reentrenamiento completo hasta t_len para pronóstico t+1
        m3 = crear_modelos()[nombre]
        if usa_scaler:
            sc3 = StandardScaler()
            x_full = sc3.fit_transform(x_all)
            x_nx = sc3.transform(x_next)
        else:
            x_full, x_nx = x_all, x_next
        m3.fit(x_full, y_all)
        p_next_raw = m3.predict_proba(x_nx)[:, 1]
        p_next_cal = p0 + alpha_opt * (p_next_raw - p0)
        preds_next_cal[nombre] = p_next_cal

        orden_n = np.argsort(p_next_raw)[::-1] + 1
        met["top_ranking_raw"] = [int(x) for x in orden_n[:top_k]]
        met["empate_con_azar"] = alpha_opt == 0.0
        met["prob_calibrada_top_pct"] = {
            str(int(b)): round(float(p_next_cal[b - 1]) * 100.0, 2)
            for b in orden_n[:top_k]
        }
        met["prob_raw_top_pct"] = {
            str(int(b)): round(float(p_next_raw[b - 1]) * 100.0, 2)
            for b in orden_n[:top_k]
        }

        if nombre == "RandomForest":
            pares_imp = sorted(
                zip(nombres_f, m3.feature_importances_),
                key=lambda x: x[1],
                reverse=True,
            )[:8]
            importancias_rf = [
                {"variable": f, "importancia_pct": round(float(imp) * 100.0, 2)}
                for f, imp in pares_imp
            ]

        resultados_modelos[nombre] = met

    # Ensamble 50/50 RF + MLP (calibrado)
    p_ens_raw = 0.5 * preds_test_raw["RandomForest"] + 0.5 * preds_test_raw["MLP"]
    p_ens_cal = 0.5 * preds_test_cal["RandomForest"] + 0.5 * preds_test_cal["MLP"]
    resultados_modelos["Ensamble_RF_MLP"] = _metricas(
        p_ens_raw, p_ens_cal, y_all[m_test], universo, k_por_sorteo, p0
    )

    # Ganador estricto en Brier Calibrado (incluyendo Azar Uniforme como competidor)
    candidatos_brier = {
        "Azar_Uniforme": round(p0 * (1.0 - p0), 5),
        "RandomForest": resultados_modelos["RandomForest"]["brier_calibrado"],
        "MLP": resultados_modelos["MLP"]["brier_calibrado"],
        "LogReg": resultados_modelos["LogReg"]["brier_calibrado"],
        "Ensamble_RF_MLP": resultados_modelos["Ensamble_RF_MLP"]["brier_calibrado"],
    }
    ganador_brier = min(candidatos_brier, key=candidatos_brier.get)

    return {
        "muestra_sorteos_total": int(mat_sorteos.shape[0]),
        "split_temporal": {
            "sorteos_train_cal": int(corte_cal - inicio),
            "sorteos_calibracion": int(cal_w),
            "sorteos_test_oos": int(test_w),
            "fecha_objetivo": str(next_fecha.date()),
        },
        "brier_baseline_azar": round(p0 * (1.0 - p0), 5),
        "ganador_brier_oos": ganador_brier,
        "modelos": resultados_modelos,
        "rf_top8_variables": importancias_rf,
    }


def _imprimir_tabla(titulo: str, grupo: dict, es_balotas: bool) -> None:
    print("-" * 92)
    print(f"{titulo} | Base Azar Brier: {grupo['brier_baseline_azar']:.5f} | Ganador Brier OOS: {grupo['ganador_brier_oos']}")
    if es_balotas:
        print(f"  {'Modelo':<16} {'BrierRaw':>9} {'BrierCal':>9} {'DeltaAzar':>10} {'alpha*':>7} {'Top5':>7} {'Top10':>7}  {'Top-5 Pred (raw)'}")
        for nom, m in grupo["modelos"].items():
            al = f"{m['alpha_shrinkage']:.3f}" if "alpha_shrinkage" in m else "  50/50"
            pred = str(m["top_ranking_raw"][:5]) if "top_ranking_raw" in m else "-"
            marca = "*" if m.get("empate_con_azar") else ""
            print(
                f"  {nom:<16} {m['brier_raw']:>9.5f} {m['brier_calibrado']:>9.5f} "
                f"{m['delta_brier_cal_vs_azar']:>+10.5f} {al:>7} {m['top5_wf']:>7.3f} {m['top10_wf']:>7.3f}  {pred}{marca}"
            )
        ref = grupo["modelos"]["RandomForest"]
        print(f"  {'Azar_Teorico':<16} {ref['brier_azar']:>9.5f} {ref['brier_azar']:>9.5f} {0.0:>+10.5f} {'-':>7} {ref['top5_azar']:>7.3f} {ref['top10_azar']:>7.3f}")
    else:
        print(f"  {'Modelo':<16} {'BrierRaw':>9} {'BrierCal':>9} {'DeltaAzar':>10} {'alpha*':>7} {'Top1%':>7} {'Top3%':>7}  {'Top-3 SB (raw)'}")
        for nom, m in grupo["modelos"].items():
            al = f"{m['alpha_shrinkage']:.3f}" if "alpha_shrinkage" in m else "  50/50"
            pred = str(m["top_ranking_raw"][:3]) if "top_ranking_raw" in m else "-"
            marca = "*" if m.get("empate_con_azar") else ""
            print(
                f"  {nom:<16} {m['brier_raw']:>9.5f} {m['brier_calibrado']:>9.5f} "
                f"{m['delta_brier_cal_vs_azar']:>+10.5f} {al:>7} {m['top1_pct']:>6.1f}% {m['top3_pct']:>6.1f}%  {pred}{marca}"
            )
        ref = grupo["modelos"]["RandomForest"]
        print(f"  {'Azar_Teorico':<16} {ref['brier_azar']:>9.5f} {ref['brier_azar']:>9.5f} {0.0:>+10.5f} {'-':>7} {ref['top1_azar_pct']:>6.1f}% {ref['top3_azar_pct']:>6.1f}%")

    imps = ", ".join(f"{x['variable']} ({x['importancia_pct']}%)" for x in grupo["rf_top8_variables"][:5])
    print(f"  Top-5 Variables RF: {imps}")


def main() -> None:
    df = pd.read_csv(CSV_PATH, sep=None, engine="python")
    col_s = next((c for c in df.columns if "sorteo" in c.lower()), None)
    if col_s:
        df = df.sort_values(col_s, ascending=True).reset_index(drop=True)

    col_f = next((c for c in df.columns if "fecha" in c.lower()), None)
    if col_f:
        df["_fecha_dt"] = pd.to_datetime(df[col_f], errors="coerce")
    else:
        df["_fecha_dt"] = pd.date_range(end=pd.Timestamp.today().normalize(), periods=len(df), freq="3D")
    df["_fecha_dt"] = df["_fecha_dt"].ffill().bfill()

    from datetime import datetime as _dt
    ultimo_s = int(df[col_s].dropna().max()) if col_s and len(df[col_s].dropna()) > 0 else None
    ultima_f = str(df["_fecha_dt"].max().date()) if len(df) > 0 else None
    resultado = {
        "fecha_ejecucion": _dt.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ultimo_sorteo_base": ultimo_s,
        "ultima_fecha_base": ultima_f,
        "juegos": {},
        "nota": "* = alpha*==0.0 (modelo contraido al prior uniforme; sin senal calibrable sobre el azar)",
    }
    print("=" * 92)
    print("BENCHMARK ESTRICTO CON LAGS (< t): RANDOM FOREST vs MLP vs LOGREG vs AZAR PURO")
    print("=" * 92)

    for juego in ("Baloto", "Revancha"):
        seed = 42 if juego == "Baloto" else 99
        cols_b = [f"{juego}_{i}" for i in range(1, 6)]
        col_sb = f"{juego}_SB"
        sub = df.dropna(subset=cols_b + [col_sb]).reset_index(drop=True)
        fechas = sub["_fecha_dt"]
        mat_b = sub[cols_b].to_numpy(dtype=int)
        mat_sb = sub[[col_sb]].to_numpy(dtype=int)

        res_b = _evaluar_grupo(mat_b, fechas, universo=43, k_por_sorteo=5, seed=seed)
        res_sb = _evaluar_grupo(mat_sb, fechas, universo=16, k_por_sorteo=1, seed=seed)
        resultado["juegos"][juego] = {"balotas": res_b, "superbalota": res_sb}

        _imprimir_tabla(f"[{juego.upper()}] BALOTAS (01-43, Test={res_b['split_temporal']['sorteos_test_oos']} sorteos)", res_b, es_balotas=True)
        _imprimir_tabla(f"[{juego.upper()}] SUPERBALOTA (01-16, Test={res_sb['split_temporal']['sorteos_test_oos']} sorteos)", res_sb, es_balotas=False)

    print("-" * 92)
    print("(*) alpha*=0.0 indica que la calibracion Brier contrajo el modelo al prior uniforme (sin ventaja verificable).")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"OK: Comparativa guardada en {OUT_PATH}")


if __name__ == "__main__":
    main()
