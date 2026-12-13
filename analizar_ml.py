from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "historico_baloto.csv"


def obtener_proximo_dia_sorteo():
    # Lunes=0, Miércoles=2, Sábado=5
    wd = datetime.now().weekday()
    if wd in (6, 0):
        return 1, "Lunes"
    if wd in (1, 2):
        return 2, "Miércoles"
    return 3, "Sábado"


def construir_dataset_ml(
    df: pd.DataFrame, prefijo: str, pos_objetivo: int, ventana: int = 25
):
    cols_bolas = [f"{prefijo}_{i}" for i in range(1, 6)]
    df_valido = df.dropna(subset=cols_bolas).copy()
    datos = df_valido[cols_bolas].astype(int).values
    dias = df_valido["Posicion_Semana"].astype(int).values

    X, Y = [], []
    retraso = np.zeros(43)

    for idx in range(len(datos)):
        if idx >= ventana:
            historial_reciente = datos[idx - ventana : idx].flatten()
            frecuencias = np.bincount(historial_reciente, minlength=44)[1:] / ventana
            features = np.concatenate([frecuencias, retraso / 50.0, [dias[idx] / 3.0]])
            target = np.zeros(43, dtype=int)
            for b in datos[idx]:
                target[b - 1] = 1
            X.append(features)
            Y.append(target)

        retraso += 1
        for b in datos[idx]:
            retraso[b - 1] = 0

    hist_actual = datos[-ventana:].flatten()
    frec_actual = np.bincount(hist_actual, minlength=44)[1:] / ventana
    x_hoy = np.concatenate([frec_actual, retraso / 50.0, [pos_objetivo / 3.0]]).reshape(
        1, -1
    )

    return np.array(X), np.array(Y), x_hoy


def sugerir_jugada(
    df: pd.DataFrame,
    prefijo: str,
    pos_objetivo: int,
    dia_nombre: str,
    n_simulaciones: int = 40000,
):
    X, Y, x_hoy = construir_dataset_ml(df, prefijo, pos_objetivo)
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=42, n_jobs=-1
    )
    clf.fit(X, Y)

    # En clasificación multisalida (43 balotas), predict_proba devuelve una lista de 43 arrays
    probas_lista = clf.predict_proba(x_hoy)
    probs = np.array(
        [
            p[0, 1] if p.shape[1] > 1 else (1.0 if clf.classes_[i][0] == 1 else 0.02)
            for i, p in enumerate(probas_lista)
        ],
        dtype=float,
    )
    probs = np.clip(probs, 0.01, None)
    probs /= probs.sum()

    sb_col = f"{prefijo}_SB"
    sbs_dia = df.loc[df["Dia_Semana"] == dia_nombre, sb_col].dropna().astype(int)
    if sbs_dia.empty:
        sbs_dia = df[sb_col].dropna().astype(int)

    sb_probs = np.bincount(sbs_dia, minlength=17)[1:].astype(float)
    sb_probs /= sb_probs.sum()

    semilla = int(datetime.now().strftime("%Y%m%d"))
    rng = np.random.default_rng(semilla)
    mejores = []

    for _ in range(n_simulaciones):
        cand = np.sort(rng.choice(np.arange(1, 44), size=5, replace=False, p=probs))
        suma = cand.sum()
        pares = np.sum(cand % 2 == 0)
        altos = np.sum(cand > 31)

        if 95 <= suma <= 135 and pares in (2, 3) and altos >= 2:
            score = probs[cand - 1].sum()
            mejores.append((score, cand))

    mejores.sort(key=lambda t: t[0], reverse=True)
    top_5 = (
        mejores[0][1]
        if mejores
        else np.sort(rng.choice(np.arange(1, 44), size=5, replace=False, p=probs))
    )
    top_sb = int(rng.choice(np.arange(1, 17), p=sb_probs))
    return top_5, top_sb


if __name__ == "__main__":
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"No existe {CSV_PATH}. Ejecuta primero: uv run python descarga_historial_baloto.py"
        )

    df = pd.read_csv(CSV_PATH)
    pos_objetivo, dia_nombre = obtener_proximo_dia_sorteo()
    ultimo_sorteo = df.iloc[-1]

    b_nums, b_sb = sugerir_jugada(df, "Baloto", pos_objetivo, dia_nombre)
    r_nums, r_sb = sugerir_jugada(df, "Revancha", pos_objetivo, dia_nombre)

    print(
        f"\n=== MODELO ENTRENADO HASTA SORTEO #{ultimo_sorteo['Sorteo_Estimado']} ({ultimo_sorteo['Fecha']}) ==="
    )
    print(
        f"=== JUGADA OPTIMIZADA PARA PRÓXIMO {dia_nombre.upper()} ({datetime.now().strftime('%Y-%m-%d')}) ==="
    )
    print(
        f"BALOTO   : {' - '.join(f'{n:02d}' for n in b_nums)}  | Superbalota: {b_sb:02d}"
    )
    print(
        f"REVANCHA : {' - '.join(f'{n:02d}' for n in r_nums)}  | Superbalota: {r_sb:02d}"
    )
