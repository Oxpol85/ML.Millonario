import re
import time
from datetime import datetime
from pathlib import Path
import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CSV_PATH = DATA_DIR / "historico_baloto.csv"

FECHA_INICIO = datetime(2017, 4, 22)
FECHA_FIN = datetime.now()

MESES = {
    "ene": 1,
    "feb": 2,
    "mar": 3,
    "abr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "ago": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dic": 12,
}

DIAS_SEMANA = {0: "Lunes", 2: "Miércoles", 5: "Sábado"}
POSICION_SEMANA = {0: 1, 2: 2, 5: 3}

COLS_BASE = [
    "Fecha",
    "Dia_Semana",
    "Posicion_Semana",
    "Baloto_1",
    "Baloto_2",
    "Baloto_3",
    "Baloto_4",
    "Baloto_5",
    "Baloto_SB",
    "Revancha_1",
    "Revancha_2",
    "Revancha_3",
    "Revancha_4",
    "Revancha_5",
    "Revancha_SB",
]


def parsear_fecha(texto_fecha: str):
    match = re.search(
        r"(\d{1,2})\s+([a-záéíóú]{3,10})\.?\s+(\d{4})", texto_fecha.lower()
    )
    if not match:
        return None
    dia = int(match.group(1))
    mes = MESES.get(match.group(2)[:3])
    anio = int(match.group(3))
    if not mes:
        return None
    try:
        return datetime(anio, mes, dia)
    except ValueError:
        return None


def actualizar_historial():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    registros_previos = []
    anio_inicio_consulta = FECHA_INICIO.year

    if CSV_PATH.exists():
        df_prev = pd.read_csv(CSV_PATH)
        if not df_prev.empty and "Fecha" in df_prev.columns:
            ultima_fecha = pd.to_datetime(df_prev["Fecha"]).max()
            anio_inicio_consulta = ultima_fecha.year
            registros_previos = df_prev[COLS_BASE].to_dict(orient="records")
            print(
                f"Base existente detectada ({len(df_prev)} sorteos). Última fecha: {ultima_fecha.strftime('%Y-%m-%d')}"
            )
            print(
                f"Actualizando desde el año {anio_inicio_consulta} hasta {FECHA_FIN.strftime('%Y-%m-%d')}..."
            )
    else:
        print(
            f"Creando base inicial desde {FECHA_INICIO.strftime('%Y-%m-%d')} hasta {FECHA_FIN.strftime('%Y-%m-%d')}..."
        )

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }
    registros_nuevos = []

    for anio in range(anio_inicio_consulta, FECHA_FIN.year + 1):
        url = f"https://resultados-de-loteria.com/baloto/resultados/{anio}"
        print(f"Consultando {url} ...")

        try:
            resp = requests.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"  [!] Error al consultar {anio}: {e}")
            continue

        soup = BeautifulSoup(resp.text, "html.parser")
        for fila in soup.find_all("tr"):
            celdas = [c.get_text(" ", strip=True) for c in fila.find_all(["td", "th"])]
            if len(celdas) < 2:
                continue

            fecha_dt = parsear_fecha(celdas[0])
            if not fecha_dt or not (FECHA_INICIO <= fecha_dt <= FECHA_FIN):
                continue

            weekday = fecha_dt.weekday()
            if weekday not in DIAS_SEMANA:
                continue

            texto_res = celdas[1]
            baloto_match = re.search(
                r"Baloto\s+([\d\s\-]+?)(?=Revancha|$)", texto_res, re.I
            )
            revancha_match = re.search(r"Revancha\s+([\d\s\-]+)", texto_res, re.I)

            nums_b = (
                [int(n) for n in re.findall(r"\d{1,2}", baloto_match.group(1))]
                if baloto_match
                else []
            )
            nums_r = (
                [int(n) for n in re.findall(r"\d{1,2}", revancha_match.group(1))]
                if revancha_match
                else []
            )

            if len(nums_b) == 6:
                registros_nuevos.append(
                    {
                        "Fecha": fecha_dt.strftime("%Y-%m-%d"),
                        "Dia_Semana": DIAS_SEMANA[weekday],
                        "Posicion_Semana": POSICION_SEMANA[weekday],
                        "Baloto_1": nums_b[0],
                        "Baloto_2": nums_b[1],
                        "Baloto_3": nums_b[2],
                        "Baloto_4": nums_b[3],
                        "Baloto_5": nums_b[4],
                        "Baloto_SB": nums_b[5],
                        "Revancha_1": nums_r[0] if len(nums_r) == 6 else pd.NA,
                        "Revancha_2": nums_r[1] if len(nums_r) == 6 else pd.NA,
                        "Revancha_3": nums_r[2] if len(nums_r) == 6 else pd.NA,
                        "Revancha_4": nums_r[3] if len(nums_r) == 6 else pd.NA,
                        "Revancha_5": nums_r[4] if len(nums_r) == 6 else pd.NA,
                        "Revancha_SB": nums_r[5] if len(nums_r) == 6 else pd.NA,
                    }
                )

        time.sleep(0.5)

    todos = registros_previos + registros_nuevos
    if not todos:
        print("No se encontraron registros nuevos ni previos.")
        return

    df = (
        pd.DataFrame(todos)
        .drop_duplicates(subset=["Fecha"], keep="last")
        .sort_values("Fecha")
        .reset_index(drop=True)
    )

    cols_revancha = [
        "Revancha_1",
        "Revancha_2",
        "Revancha_3",
        "Revancha_4",
        "Revancha_5",
        "Revancha_SB",
    ]
    for col in cols_revancha:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    # Discriminar etapa de 2 días vs 3 días (ampliación al Lunes)
    lunes_fechas = df.loc[df["Dia_Semana"] == "Lunes", "Fecha"]
    primer_lunes = lunes_fechas.min() if not lunes_fechas.empty else "9999-12-31"
    df.insert(
        3,
        "Esquema_Semanal",
        df["Fecha"].apply(
            lambda f: (
                "3_Dias (Lun-Mie-Sab)" if f >= primer_lunes else "2_Dias (Mie-Sab)"
            )
        ),
    )

    # Anclar numeración oficial al Sorteo #2746 del 2026-12-09
    ref_idx = df.index[df["Fecha"] == "2026-12-09"]
    if len(ref_idx) > 0:
        df.insert(0, "Sorteo_Estimado", 2746 + (df.index - ref_idx[0]))
    else:
        total = len(df)
        df.insert(0, "Sorteo_Estimado", range(2746 - total + 1, 2747))

    df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")

    print(f"\nBase actualizada en '{CSV_PATH}' -> Total: {len(df)} sorteos.")
    print(
        f"Último sorteo registrado: #{df['Sorteo_Estimado'].iloc[-1]} ({df['Fecha'].iloc[-1]} - {df['Dia_Semana'].iloc[-1]})"
    )
    print("\n--- Discriminación por Esquema y Día de la Semana ---")
    resumen = (
        df.groupby(["Esquema_Semanal", "Posicion_Semana", "Dia_Semana"])
        .size()
        .reset_index(name="Total_Sorteos")
    )
    print(resumen.to_string(index=False))


if __name__ == "__main__":
    actualizar_historial()
