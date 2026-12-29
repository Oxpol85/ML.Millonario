from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "historico_baloto.csv"
REPORT_PATH = BASE_DIR / "reports" / "diagnostico_ml.json"


def obtener_proximo_dia_sorteo():
    # Próximo sorteo desde el último registro del CSV (Lun=1 -> Mie=2 -> Sab=3 -> Lun=1)
    if CSV_PATH.exists():
        df_tmp = pd.read_csv(CSV_PATH, sep=None, engine="python", encoding="utf-8-sig")
        cols_s = [c for c in df_tmp.columns if "sorteo" in c.lower() and pd.api.types.is_numeric_dtype(df_tmp[c])]
        if cols_s:
            df_tmp = df_tmp.dropna(subset=[cols_s[0]]).sort_values(cols_s[0], ascending=True)
        if "Posicion_Semana" in df_tmp.columns and len(df_tmp.dropna(subset=["Posicion_Semana"])) > 0:
            ult_pos = int(df_tmp["Posicion_Semana"].dropna().iloc[-1])
            siguiente = {1: (2, "Miércoles"), 2: (3, "Sábado"), 3: (1, "Lunes")}
            if ult_pos in siguiente:
                return siguiente[ult_pos]
    wd = datetime.now().weekday()
    if wd in (6, 0):
        return 1, "Lunes"
    if wd in (1, 2):
        return 2, "Miércoles"
    return 3, "Sábado"


def extraer_matrices(
    df: pd.DataFrame,
    prefijo: str,
    ventana_corta: int = 15,
    ventana_larga: int = 40,
):
    cols_bolas = [f"{prefijo}_{i}" for i in range(1, 6)]
    df_valido = df.dropna(subset=cols_bolas).reset_index(drop=True)
    datos = df_valido[cols_bolas].astype(int).values
    dias = df_valido["Posicion_Semana"].astype(int).values
    esquemas = (df_valido["Esquema_Semanal"] == "3_Dias (Lun-Mie-Sab)").astype(float).values

    X, Y = [], []
    retraso = np.zeros(43, dtype=float)
    conteo_dia = {
        1: np.zeros(43, dtype=float),
        2: np.zeros(43, dtype=float),
        3: np.zeros(43, dtype=float),
    }
    total_dia = {1: 0, 2: 0, 3: 0}

    for idx in range(len(datos)):
        dia_actual = int(dias[idx])
        if idx >= ventana_larga:
            hist_corto = datos[idx - ventana_corta : idx].flatten()
            hist_largo = datos[idx - ventana_larga : idx].flatten()

            frec_corta = np.bincount(hist_corto, minlength=44)[1:] / ventana_corta
            frec_larga = np.bincount(hist_largo, minlength=44)[1:] / ventana_larga
            retraso_norm = np.clip(retraso, 0, 60) / 60.0

            if total_dia[dia_actual] > 0:
                frec_dia = conteo_dia[dia_actual] / total_dia[dia_actual]
            else:
                frec_dia = np.full(43, 5.0 / 43.0)

            features = np.concatenate(
                [
                    frec_corta,
                    frec_larga,
                    retraso_norm,
                    frec_dia,
                    [dia_actual / 3.0, esquemas[idx]],
                ]
            )
            target = np.zeros(43, dtype=int)
            for b in datos[idx]:
                target[b - 1] = 1

            X.append(features)
            Y.append(target)

        retraso += 1
        for b in datos[idx]:
            retraso[b - 1] = 0
            conteo_dia[dia_actual][b - 1] += 1
        total_dia[dia_actual] += 1

    return np.array(X), np.array(Y), datos, dias, retraso, conteo_dia, total_dia


def entrenar_y_predecir_probs(X_train: np.ndarray, Y_train: np.ndarray, x_pred: np.ndarray):
    rf = RandomForestClassifier(
        n_estimators=160, max_depth=8, min_samples_leaf=4, random_state=42, n_jobs=-1
    )
    et = ExtraTreesClassifier(
        n_estimators=160, max_depth=8, min_samples_leaf=4, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, Y_train)
    et.fit(X_train, Y_train)

    probs_rf = rf.predict_proba(x_pred)
    probs_et = et.predict_proba(x_pred)

    probs = np.zeros(43, dtype=float)
    for i in range(43):
        p1 = probs_rf[i][0, 1] if probs_rf[i].shape[1] > 1 else 0.05
        p2 = probs_et[i][0, 1] if probs_et[i].shape[1] > 1 else 0.05
        probs[i] = 0.5 * (p1 + p2)

    return probs


def evaluar_walk_forward(
    df: pd.DataFrame,
    prefijo: str,
    X: np.ndarray,
    Y: np.ndarray,
    n_eval: int | None = None,
    paso_reentreno: int = 30,
):
    total_muestras = len(X)
    if n_eval is None:
        min_train = max(200, int(total_muestras * 0.25))
        inicio_eval = min(min_train, max(50, total_muestras - 30))
    else:
        inicio_eval = max(50, total_muestras - n_eval)
    aciertos_top5 = []
    aciertos_top10 = []
    brier_scores = []

    rf, et = None, None
    for idx in range(inicio_eval, total_muestras):
        if rf is None or (idx - inicio_eval) % paso_reentreno == 0:
            rf = RandomForestClassifier(
                n_estimators=120, max_depth=8, min_samples_leaf=4, random_state=42, n_jobs=-1
            )
            et = ExtraTreesClassifier(
                n_estimators=120, max_depth=8, min_samples_leaf=4, random_state=42, n_jobs=-1
            )
            rf.fit(X[:idx], Y[:idx])
            et.fit(X[:idx], Y[:idx])

        x_t = X[idx].reshape(1, -1)
        y_t = Y[idx]
        p_rf = rf.predict_proba(x_t)
        p_et = et.predict_proba(x_t)
        probs = np.array(
            [
                0.5
                * (
                    (p_rf[i][0, 1] if p_rf[i].shape[1] > 1 else 0.05)
                    + (p_et[i][0, 1] if p_et[i].shape[1] > 1 else 0.05)
                )
                for i in range(43)
            ]
        )

        top5_idx = np.argsort(probs)[::-1][:5]
        top10_idx = np.argsort(probs)[::-1][:10]

        aciertos_top5.append(int(y_t[top5_idx].sum()))
        aciertos_top10.append(int(y_t[top10_idx].sum()))
        brier_scores.append(float(np.mean((probs - y_t) ** 2)))

    sb_col = f"{prefijo}_SB"
    sbs = df[sb_col].dropna().astype(int).values
    aciertos_sb_top3 = 0
    eval_sb = (
        min(len(aciertos_top5), max(1, len(sbs) - 100))
        if n_eval is None
        else min(n_eval, max(1, len(sbs) - 30))
    )
    for k in range(len(sbs) - eval_sb, len(sbs)):
        conteo = np.bincount(sbs[:k], minlength=17)[1:]
        top3_sb = np.argsort(conteo)[::-1][:3] + 1
        if sbs[k] in top3_sb:
            aciertos_sb_top3 += 1

    n_ok = max(1, len(aciertos_top5))
    prom_t5 = float(np.mean(aciertos_top5))
    prom_t10 = float(np.mean(aciertos_top10))
    brier_med = float(np.mean(brier_scores))
    mu_t5 = 25.0 / 43.0
    sd_t5 = float(np.sqrt(5.0 * (5.0 / 43.0) * (38.0 / 43.0) * (38.0 / 42.0)))
    mu_t10 = 50.0 / 43.0
    sd_t10 = float(np.sqrt(10.0 * (5.0 / 43.0) * (38.0 / 43.0) * (33.0 / 42.0)))
    p_sb0 = 3.0 / 16.0
    tasa_sb = aciertos_sb_top3 / max(1, eval_sb)
    se_sb = float(np.sqrt(p_sb0 * (1.0 - p_sb0) / max(1, eval_sb)))
    brier_azar = (5.0 / 43.0) * (38.0 / 43.0)
    z_t5 = (prom_t5 - mu_t5) / (sd_t5 / float(np.sqrt(n_ok)))
    z_t10 = (prom_t10 - mu_t10) / (sd_t10 / float(np.sqrt(n_ok)))
    z_sb = (tasa_sb - p_sb0) / se_sb
    max_abs_z = max(abs(z_t5), abs(z_t10), abs(z_sb))
    if max_abs_z < 1.96:
        veredicto = "Compatible con azar uniforme (|z| < 1.96 al 95%)"
    elif max(z_t5, z_t10, z_sb) >= 1.96:
        veredicto = "Desvío positivo marginal (validar con calibración Brier OOS)"
    else:
        veredicto = "Por debajo del azar teórico (|z| >= 1.96)"

    dist = {str(h): aciertos_top5.count(h) for h in range(6)}
    return {
        "modo_evaluacion": "walk_forward_historico_completo" if n_eval is None else f"ultimos_{n_eval}",
        "sorteos_train_inicial": int(inicio_eval),
        "paso_reentreno": int(paso_reentreno),
        "sorteos_evaluados": len(aciertos_top5),
        "evaluacion_sb_sorteos": int(eval_sb),
        "promedio_aciertos_top5": round(prom_t5, 3),
        "baseline_azar_top5": round(mu_t5, 3),
        "z_top5": round(z_t5, 2),
        "promedio_aciertos_top10": round(prom_t10, 3),
        "baseline_azar_top10": round(mu_t10, 3),
        "z_top10": round(z_t10, 2),
        "brier_score": round(brier_med, 5),
        "brier_azar_teorico": round(brier_azar, 5),
        "delta_brier_vs_azar": round(brier_med - brier_azar, 5),
        "distribucion_aciertos_top5": dist,
        "tasa_sb_top3_pct": round(100.0 * tasa_sb, 1),
        "baseline_sb_top3_pct": round(100.0 * p_sb0, 1),
        "z_sb_top3": round(z_sb, 2),
        "veredicto_estadistico": veredicto,
    }


def generar_portafolio_sugerencias(
    df: pd.DataFrame,
    prefijo: str,
    probs_ml: np.ndarray,
    datos: np.ndarray,
    retraso: np.ndarray,
    conteo_dia: dict,
    total_dia: dict,
    pos_objetivo: int,
    dia_nombre: str,
    n_simulaciones: int = 50000,
):
    hist_20 = datos[-20:].flatten()
    frec_20 = np.bincount(hist_20, minlength=44)[1:] / 20.0
    frec_dia = (
        conteo_dia[pos_objetivo] / total_dia[pos_objetivo]
        if total_dia[pos_objetivo] > 0
        else np.full(43, 5.0 / 43.0)
    )

    p_equilibrada = np.clip(probs_ml, 0.01, None)
    p_equilibrada /= p_equilibrada.sum()

    p_momentum = np.clip(0.50 * probs_ml + 0.30 * frec_20 + 0.20 * frec_dia, 0.01, None)
    p_momentum /= p_momentum.sum()

    retraso_peso = np.clip(retraso, 1, 60) / 60.0
    p_rezagada = np.clip(0.45 * probs_ml + 0.55 * (retraso_peso * 0.25), 0.01, None)
    p_rezagada /= p_rezagada.sum()

    sb_col = f"{prefijo}_SB"
    sbs_dia = df.loc[df["Dia_Semana"] == dia_nombre, sb_col].dropna().astype(int)
    sbs_all = df[sb_col].dropna().astype(int)
    prob_sb_all = np.bincount(sbs_all, minlength=17)[1:].astype(float) / len(sbs_all)
    prob_sb_dia = (
        np.bincount(sbs_dia, minlength=17)[1:].astype(float) / len(sbs_dia)
        if not sbs_dia.empty
        else prob_sb_all
    )
    sb_blend = 0.6 * prob_sb_dia + 0.4 * prob_sb_all
    top3_sb = (np.argsort(sb_blend)[::-1][:3] + 1).tolist()

    semilla = int(datetime.now().strftime("%Y%m%d"))
    rng = np.random.default_rng(semilla)

    estrategias = [
        ("A - Consenso ML Equilibrada", p_equilibrada, top3_sb[0]),
        ("B - Momentum & Día Objetivo", p_momentum, top3_sb[1]),
        ("C - Rezagadas & Altos (>31)", p_rezagada, top3_sb[2]),
    ]

    sugerencias = []
    usadas = set()

    for nombre_est, pesos, sb_sugerida in estrategias:
        candidatos = []
        for _ in range(n_simulaciones):
            cand = np.sort(rng.choice(np.arange(1, 44), size=5, replace=False, p=pesos))
            tupla = tuple(int(x) for x in cand)
            if tupla in usadas:
                continue
            suma = int(cand.sum())
            pares = int(np.sum(cand % 2 == 0))
            altos = int(np.sum(cand > 31))
            consecutivos = int(np.sum(np.diff(cand) == 1))

            if 95 <= suma <= 135 and pares in (2, 3) and altos >= 2 and consecutivos <= 1:
                score = float(pesos[cand - 1].sum())
                candidatos.append((score, tupla, suma, pares, altos))

        candidatos.sort(key=lambda t: t[0], reverse=True)
        elegida = candidatos[0]
        usadas.add(elegida[1])
        sugerencias.append(
            {
                "estrategia": nombre_est,
                "numeros": list(elegida[1]),
                "superbalota": int(sb_sugerida),
                "suma": elegida[2],
                "pares_impares": f"{elegida[3]}P/{5 - elegida[3]}I",
                "mayores_31": elegida[4],
            }
        )

    radar = {
        "top6_radar_ml": (np.argsort(probs_ml)[::-1][:6] + 1).tolist(),
        "top5_calientes_20": (np.argsort(frec_20)[::-1][:5] + 1).tolist(),
        "top5_rezagadas_gap": (np.argsort(retraso)[::-1][:5] + 1).tolist(),
        "top5_afinidad_dia": (np.argsort(frec_dia)[::-1][:5] + 1).tolist(),
        "top3_superbalotas": top3_sb,
    }
    return sugerencias, radar


def ejecutar_diagnostico_completo():
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"No existe {CSV_PATH}. Ejecuta primero: uv run python descarga_historial_baloto.py"
        )

    df = pd.read_csv(CSV_PATH)
    pos_objetivo, dia_nombre = obtener_proximo_dia_sorteo()
    ultimo = df.iloc[-1]
    sorteo_base = ultimo["Sorteo_Estimado"]
    fecha_base = ultimo["Fecha"]

    print("\n" + "=" * 68)
    print(f"DIAGNÓSTICO ML BALOTO & REVANCHA | BASE: #{sorteo_base} ({fecha_base})")
    print(f"OBJETIVO DEL CÁLCULO: PRÓXIMO {dia_nombre.upper()} ({datetime.now():%Y-%m-%d})")
    print("=" * 68)

    reporte_json = {
        "fecha_ejecucion": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ultimo_sorteo_base": int(sorteo_base),
        "fecha_ultimo_sorteo": str(fecha_base),
        "proximo_dia_objetivo": dia_nombre,
        "juegos": {},
    }

    for prefijo in ("Baloto", "Revancha"):
        X, Y, datos, _, retraso, conteo_dia, total_dia = extraer_matrices(df, prefijo)

        hist_corto = datos[-15:].flatten()
        hist_largo = datos[-40:].flatten()
        frec_corta = np.bincount(hist_corto, minlength=44)[1:] / 15.0
        frec_larga = np.bincount(hist_largo, minlength=44)[1:] / 40.0
        retraso_norm = np.clip(retraso, 0, 60) / 60.0
        frec_dia = (
            conteo_dia[pos_objetivo] / total_dia[pos_objetivo]
            if total_dia[pos_objetivo] > 0
            else np.full(43, 5.0 / 43.0)
        )
        x_proximo = np.concatenate(
            [frec_corta, frec_larga, retraso_norm, frec_dia, [pos_objetivo / 3.0, 1.0]]
        ).reshape(1, -1)

        probs_ml = entrenar_y_predecir_probs(X, Y, x_proximo)
        metricas_eval = evaluar_walk_forward(df, prefijo, X, Y, n_eval=None, paso_reentreno=30)
        sugerencias, radar = generar_portafolio_sugerencias(
            df,
            prefijo,
            probs_ml,
            datos,
            retraso,
            conteo_dia,
            total_dia,
            pos_objetivo,
            dia_nombre,
        )

        reporte_json["juegos"][prefijo] = {
            "evaluacion_walk_forward": metricas_eval,
            "radar_estadistico": radar,
            "jugadas_sugeridas": sugerencias,
        }

        n_eval_res = metricas_eval["sorteos_evaluados"]
        print(f"\n>>> [{prefijo.upper()}] EVALUACIÓN WALK-FORWARD OOS AMPLIADA ({n_eval_res} SORTEOS)")
        print(
            f"  Aciertos Top-5 : {metricas_eval['promedio_aciertos_top5']} balotas/sorteo "
            f"(Azar teórico: {metricas_eval['baseline_azar_top5']})"
        )
        print(
            f"  Aciertos Top-10: {metricas_eval['promedio_aciertos_top10']} balotas/sorteo "
            f"(Azar teórico: {metricas_eval['baseline_azar_top10']})"
        )
        print(
            f"  Superbalota T-3: {metricas_eval['tasa_sb_top3_pct']}% "
            f"(Azar teórico: {metricas_eval['baseline_sb_top3_pct']}%) | "
            f"Brier Score: {metricas_eval['brier_score']}"
        )
        print(f"  Distribución aciertos Top-5: {metricas_eval['distribucion_aciertos_top5']}")

        print(f"\n>>> [{prefijo.upper()}] RADAR DE DIAGNÓSTICO ACTUAL")
        print(f"  Top 6 Ensamble ML : {radar['top6_radar_ml']}")
        print(f"  Top 5 Calientes   : {radar['top5_calientes_20']}")
        print(f"  Top 5 Rezagadas   : {radar['top5_rezagadas_gap']}")
        print(
            f"  Afinidad {dia_nombre:<9}: {radar['top5_afinidad_dia']} "
            f"| SB Top-3: {radar['top3_superbalotas']}"
        )

        print(f"\n>>> [{prefijo.upper()}] SUGERENCIAS DE JUGADA BASADAS EN DIAGNÓSTICO")
        for s in sugerencias:
            nums_fmt = " - ".join(f"{n:02d}" for n in s["numeros"])
            print(
                f"  {s['estrategia']:<30} -> {nums_fmt} | SB: {s['superbalota']:02d} "
                f"(Suma:{s['suma']}, {s['pares_impares']}, >31:{s['mayores_31']})"
            )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(reporte_json, f, indent=2, ensure_ascii=False)

    print("\n" + "-" * 68)
    print(f"Reporte de diagnóstico guardado en: {REPORT_PATH}")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    ejecutar_diagnostico_completo()