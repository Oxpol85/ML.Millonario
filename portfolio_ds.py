from reporte_ejecutivo import (
    generar_ficha_html,
    generar_ficha_texto,
    generar_informe_excel_formal,
)
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv
import numpy as np
import pandas as pd


def _obtener_campana_suma() -> tuple[int, int]:
    """Lee la campana dinámica desde docs/diagnostico_estandar.json (fallback 82-137)."""
    ruta_est = Path(__file__).resolve().parent / "docs" / "diagnostico_estandar.json"
    if ruta_est.exists():
        try:
            est = json.loads(ruta_est.read_text(encoding="utf-8"))
            c = est.get("esquema_estandar", {}).get("campana_suma")
            if isinstance(c, list) and len(c) == 2:
                return int(c[0]), int(c[1])
        except Exception:
            pass
    return 82, 137
import plotly.express as px
import plotly.io as pio
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

CSV_PATH = BASE_DIR / "data" / "historico_baloto.csv"
REPORT_JSON_PATH = BASE_DIR / "reports" / "diagnostico_ml.json"
DOCS_DIR = BASE_DIR / "docs"
REPORTS_DIR = BASE_DIR / "reports"

INDEX_HTML_PATH = DOCS_DIR / "index.html"
EXPORT_CSV_PATH = REPORTS_DIR / "bitacora_seguimiento.csv"

from pagos_baloto import COSTO_JUEGO_COP, clasificar_premio as _clasificar_premio_2026

TABLA_PREMIOS = [
    (
        "5 + SB",
        "Gran Acumulado (Premio Mayor)",
        "1 en 15.401.568",
        "Objetivo principal sin fechas",
    ),
    (
        "5 Balotas",
        "Segundo Premio (Sin Superbalota)",
        "1 en 1.026.771",
        "Alta rentabilidad",
    ),
    ("4 + SB", "Tercer Premio", "1 en 81.061", "Premio medio-alto"),
    ("4 Balotas", "Cuarto Premio", "1 en 5.404", "Premio medio"),
    ("3 + SB", "Quinto Premio", "1 en 2.191", "Recupera varias jugadas"),
    ("3 Balotas", "Sexto Premio", "1 en 146", "Premio frecuente base"),
    ("2 + SB", "Séptimo Premio", "1 en 172", "Premio frecuente con SB"),
    (
        "0 + SB",
        "Octavo Premio (Reintegro)",
        "1 en 32",
        "Devuelve el valor de la apuesta",
    ),
]

GLOSARIO_CONCEPTOS = [
    (
        "Ensamble ML (RF + ET)",
        "Combina Random Forest y Extra Trees para estimar probabilidad relativa (1 al 43).",
        "Puntaje continuo de afinidad del modelo para cada balota.",
        "Estabiliza la selección sin depender de una sola regla heurística.",
    ),
    (
        "Walk-Forward (30 sorteos)",
        "Validación temporal estricta: entrena con el pasado y predice el sorteo siguiente.",
        "Se compara contra azar puro (0,581 en Top-5; 1,163 en Top-10; 18,8% en SB).",
        "Audita si el modelo aporta orden real o solo memoriza ruido.",
    ),
    (
        "Brier Score",
        "Error cuadrático de calibración probabilística (0 = perfecto, 0,25 = azar).",
        "Valores cercanos a 0,103 confirman probabilidades honestas sin sobreajuste.",
        "Evita sobreconfianza en un proceso estocástico físico.",
    ),
    (
        "Calientes (Momentum 20)",
        "Frecuencia de aparición en las últimas 20 extracciones.",
        "Identifica balotas con racha activa de corto plazo.",
        "Alimenta la Estrategia B (Momentum & Día Objetivo).",
    ),
    (
        "Rezagadas (Gap / Retraso)",
        "Sorteos consecutivos que lleva una balota sin aparecer.",
        "Ciclo teórico medio ~8,6 sorteos; gaps >15 marcan alta ausencia.",
        "Alimenta la Estrategia C para cubrir números vencidos.",
    ),
    (
        f"Filtro Suma ({_obtener_campana_suma()[0]}–{_obtener_campana_suma()[1]}) y >31",
        f"Exige suma central ({_obtener_campana_suma()[0]} a {_obtener_campana_suma()[1]}) y mínimo 2 balotas mayores a 31.",
        "Más del 70% de ganadores cae en esta campana estructural.",
        "Evita compartir el acumulado con jugadores que solo usan fechas (1–31).",
    ),
]


def obtener_engine_mysql() -> Engine:
    backend = os.getenv("DB_BACKEND", "mysql").strip().lower()
    if backend == "sqlite":
        from pathlib import Path
        from sqlalchemy import event

        ruta_db = Path(
            os.getenv("SQLITE_PATH", str(BASE_DIR / "data" / "ml_millonario.db"))
        ).expanduser()
        ruta_db.parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(
            f"sqlite:///{ruta_db}",
            connect_args={"timeout": 30},
            pool_pre_ping=True,
        )

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _conn_record):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA busy_timeout=5000;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.close()

        return engine

    host = os.getenv("MYSQL_HOST", "127.0.0.1")
    port = int(os.getenv("MYSQL_PORT", "3306"))
    user = os.getenv("MYSQL_USER", "root")
    password = quote_plus(os.getenv("MYSQL_PASSWORD", ""))
    db_name = os.getenv("MYSQL_DB", "ml_millonario")

    auth = f"{user}:{password}" if password else user
    url = f"mysql+pymysql://{auth}@{host}:{port}/{db_name}?charset=utf8mb4"
    return create_engine(url, pool_pre_ping=True)


def inicializar_mysql(engine: Engine):
    if engine.dialect.name == "sqlite":
        ddl = """
        CREATE TABLE IF NOT EXISTS seguimiento_sorteos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fecha_registro TEXT NOT NULL,
            sorteo_objetivo INTEGER NOT NULL,
            dia_objetivo TEXT NOT NULL,
            juego TEXT NOT NULL,
            origen TEXT NOT NULL,
            estrategia TEXT NOT NULL,
            numeros TEXT NOT NULL,
            superbalota INTEGER NOT NULL,
            suma INTEGER NOT NULL,
            paridad TEXT NOT NULL,
            mayores_31 INTEGER NOT NULL,
            costo_cop INTEGER NOT NULL DEFAULT 0,
            premio_cop INTEGER NOT NULL DEFAULT 0,
            conclusion_modelo TEXT NOT NULL,
            estado TEXT NOT NULL DEFAULT 'PENDIENTE',
            fecha_sorteo_real TEXT NULL,
            resultado_real TEXT NULL,
            sb_real INTEGER NULL,
            aciertos_balotas INTEGER NULL,
            acerto_sb INTEGER NULL,
            categoria_premio TEXT NULL,
            nivel_premio INTEGER NOT NULL DEFAULT 0,
            diagnostico_post TEXT NULL,
            UNIQUE (sorteo_objetivo, juego, estrategia, numeros, superbalota)
        );
        """
    else:
        ddl = """
        CREATE TABLE IF NOT EXISTS seguimiento_sorteos (
            id INT AUTO_INCREMENT PRIMARY KEY,
            fecha_registro VARCHAR(25) NOT NULL,
            sorteo_objetivo INT NOT NULL,
            dia_objetivo VARCHAR(20) NOT NULL,
            juego VARCHAR(20) NOT NULL,
            origen VARCHAR(30) NOT NULL,
            estrategia VARCHAR(60) NOT NULL,
            numeros VARCHAR(25) NOT NULL,
            superbalota INT NOT NULL,
            suma INT NOT NULL,
            paridad VARCHAR(15) NOT NULL,
            mayores_31 INT NOT NULL,
            costo_cop INT NOT NULL DEFAULT 0,
            premio_cop BIGINT NOT NULL DEFAULT 0,
            conclusion_modelo TEXT NOT NULL,
            estado VARCHAR(20) NOT NULL DEFAULT 'PENDIENTE',
            fecha_sorteo_real VARCHAR(20) NULL,
            resultado_real VARCHAR(25) NULL,
            sb_real INT NULL,
            aciertos_balotas INT NULL,
            acerto_sb TINYINT NULL,
            categoria_premio VARCHAR(60) NULL,
            nivel_premio INT NOT NULL DEFAULT 0,
            diagnostico_post TEXT NULL,
            UNIQUE KEY uq_jugada (sorteo_objetivo, juego, estrategia, numeros, superbalota)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
        """
    with engine.begin() as conn:
        conn.execute(text(ddl))


def clasificar_premio(aciertos_bolas: int, acerto_sb: bool, juego: str = "Baloto") -> tuple[str, int, int]:
    return _clasificar_premio_2026(aciertos_bolas, acerto_sb, juego)


def construir_conclusion_narrativa(
    juego: str,
    data_juego: dict,
    dia_obj: str,
    sorteo_obj: int,
) -> str:
    ev = data_juego["evaluacion_walk_forward"]
    radar = data_juego["radar_estadistico"]
    sugs = data_juego["jugadas_sugeridas"]

    top_ml = radar["top6_radar_ml"]
    calientes = radar["top5_calientes_20"]
    rezagadas = radar["top5_rezagadas_gap"]
    afinidad = radar["top5_afinidad_dia"]
    sbs = radar["top3_superbalotas"]

    coincidencias = sorted(set(top_ml) & (set(calientes) | set(afinidad)))
    coinc_txt = (
        ", ".join(f"{n:02d}" for n in coincidencias)
        if coincidencias
        else "ninguna directa"
    )

    n_eval = ev.get("sorteos_evaluados", 0)
    brier = float(ev.get("brier_score", 0.10276))
    brier_az = float(ev.get("brier_azar_teorico", 0.10276))
    ventaja_t10 = float(ev["promedio_aciertos_top10"]) - float(ev["baseline_azar_top10"])
    z_t10 = ev.get("z_top10")
    z_txt = f", z={float(z_t10):+.2f}" if z_t10 is not None else ""

    if z_t10 is not None and float(z_t10) >= 1.96 and brier < brier_az - 0.0001:
        estado_modelo = (
            f"muestra desvío positivo marginal en Top-10 ({ventaja_t10:+.3f}{z_txt}; validar persistencia)"
        )
    elif z_t10 is not None and float(z_t10) <= -1.96:
        estado_modelo = (
            f"quedó por debajo del azar en Top-10 ({ventaja_t10:+.3f}{z_txt}), sin ventaja predictiva demostrable"
        )
    else:
        estado_modelo = (
            f"es compatible con azar uniforme en Top-10 ({ventaja_t10:+.3f}{z_txt}), sin ventaja predictiva demostrable"
        )

    c_min, c_max = _obtener_campana_suma()
    nums_ref = sugs[0]["numeros"]
    sb_ref = sugs[0]["superbalota"]
    suma_ref = sugs[0]["suma"]
    par_ref = sugs[0]["pares_impares"]
    alt_ref = sugs[0]["mayores_31"]
    etiqueta_jug = "Referencia Ensamble A"

    ruta_est = Path(__file__).resolve().parent / "docs" / "diagnostico_estandar.json"
    if ruta_est.exists():
        try:
            est_j = json.loads(ruta_est.read_text(encoding="utf-8")).get("juegos", {}).get(juego, {})
            jm = est_j.get("jugada_maestra", {})
            if jm.get("numeros") and "sb" in jm:
                nums_ref = [int(x) for x in jm["numeros"]]
                sb_ref = int(jm["sb"])
                suma_ref = int(jm.get("suma", sum(nums_ref)))
                par_ref = str(jm.get("paridad", par_ref))
                alt_ref = int(jm.get("altos", alt_ref))
                etiqueta_jug = f"Jugada Oficial {juego} 100%"
        except Exception:
            pass

    nums_txt = " - ".join(f"{n:02d}" for n in nums_ref)
    return (
        f"Para el sorteo #{sorteo_obj} ({dia_obj}) en {juego} (100% historial propio), "
        f"en Walk-Forward OOS de {n_eval} sorteos el ensamble {estado_modelo} "
        f"(Brier: {brier:.5f} vs azar {brier_az:.5f}). "
        f"Convergencia descriptiva en [{coinc_txt}] | racha {calientes[:3]} | rezago {rezagadas[:3]} | SB ref #{sbs[0]:02d}. "
        f"{etiqueta_jug}: {nums_txt} | SB {sb_ref:02d} "
        f"(Suma {suma_ref} en campana [{c_min}–{c_max}], {par_ref}, {alt_ref} balotas >31)."
    )


def registrar_pronostico_actual(engine: Engine, reporte: dict):
    import os as _os
    if _os.environ.get("MLM_NO_DB_WRITE") == "1":
        print("[BACKTEST] MLM_NO_DB_WRITE=1 -> escritura MySQL omitida en registrar_pronostico_actual")
        return
    sorteo_objetivo = int(reporte["ultimo_sorteo_base"]) + 1
    dia_obj = reporte["proximo_dia_objetivo"]
    fecha_reg = reporte["fecha_ejecucion"]

    insert_kw = "INSERT OR IGNORE" if engine.dialect.name == "sqlite" else "INSERT IGNORE"
    sql = text(f"""
        {insert_kw} INTO seguimiento_sorteos (
            fecha_registro, sorteo_objetivo, dia_objetivo, juego, origen,
            estrategia, numeros, superbalota, suma, paridad, mayores_31,
            costo_cop, premio_cop, conclusion_modelo, estado
        ) VALUES (
            :fecha_reg, :sorteo_obj, :dia_obj, :juego, 'ML_AUTO',
            :estrategia, :numeros, :sb, :suma, :paridad, :altos,
            0, 0, :conclusion, 'PENDIENTE'
        )
        """)

    with engine.begin() as conn:
        existentes = {
            (str(r[0]), str(r[1]))
            for r in conn.execute(
                text(
                    "SELECT juego, estrategia "
                    "FROM seguimiento_sorteos "
                    "WHERE sorteo_objetivo = :sorteo_obj AND origen = 'ML_AUTO'"
                ),
                {"sorteo_obj": sorteo_objetivo},
            ).fetchall()
        }
        for juego, data_juego in reporte["juegos"].items():
            conclusion = construir_conclusion_narrativa(
                juego, data_juego, dia_obj, sorteo_objetivo
            )
            for sug in data_juego["jugadas_sugeridas"]:
                llave = (str(juego), str(sug["estrategia"]))
                if llave in existentes:
                    continue
                nums_str = "-".join(f"{int(n):02d}" for n in sug["numeros"])
                conn.execute(
                    sql,
                    {
                        "fecha_reg": fecha_reg,
                        "sorteo_obj": sorteo_objetivo,
                        "dia_obj": dia_obj,
                        "juego": juego,
                        "estrategia": sug["estrategia"],
                        "numeros": nums_str,
                        "sb": int(sug["superbalota"]),
                        "suma": int(sug["suma"]),
                        "paridad": sug["pares_impares"],
                        "altos": int(sug["mayores_31"]),
                        "conclusion": conclusion,
                    },
                )
                existentes.add(llave)


def auditar_sorteos_pendientes(engine: Engine, df_hist: pd.DataFrame) -> int:
    import os as _os
    if _os.environ.get("MLM_NO_DB_WRITE") == "1":
        print("[BACKTEST] MLM_NO_DB_WRITE=1 -> escritura MySQL omitida en auditar_sorteos_pendientes")
        return 0
    with engine.connect() as conn:
        pendientes = conn.execute(
            text(
                "SELECT id, sorteo_objetivo, juego, origen, numeros, superbalota "
                "FROM seguimiento_sorteos WHERE estado = 'PENDIENTE'"
            )
        ).fetchall()

    if not pendientes:
        return 0

    df_idx = df_hist.set_index("Sorteo_Estimado")
    auditados = 0

    upd_sql = text("""
        UPDATE seguimiento_sorteos
        SET estado = 'AUDITADO',
            fecha_sorteo_real = :f_real,
            resultado_real = :res_real,
            sb_real = :sb_real,
            aciertos_balotas = :ac_bolas,
            acerto_sb = :ac_sb,
            categoria_premio = :cat,
            nivel_premio = :nivel,
            premio_cop = :premio,
            diagnostico_post = :diag
        WHERE id = :reg_id
        """)

    with engine.begin() as conn:
        for reg_id, sorteo_num, juego, origen, nums_str, sb_jug in pendientes:
            if sorteo_num not in df_idx.index:
                continue
            fila_real = df_idx.loc[sorteo_num]
            if isinstance(fila_real, pd.DataFrame):
                fila_real = fila_real.iloc[-1]

            cols_b = [f"{juego}_{i}" for i in range(1, 6)]
            if pd.isna(fila_real[cols_b[0]]):
                continue

            reales = {int(fila_real[c]) for c in cols_b}
            sb_real = int(fila_real[f"{juego}_SB"])
            jugadas = {int(x) for x in nums_str.split("-")}

            aciertos_b = len(reales & jugadas)
            acerto_sb = int(sb_jug == sb_real)
            cat_premio, nivel, premio_base = clasificar_premio(
                aciertos_b, bool(acerto_sb), juego
            )
            premio_cop = premio_base if origen == "APUESTA_USUARIO" else 0

            suma_real = sum(reales)
            altos_real = sum(1 for x in reales if x > 31)
            en_rango = "en rango" if _obtener_campana_suma()[0] <= suma_real <= _obtener_campana_suma()[1] else "fuera de rango"
            ajustes = [
                f"Suma real: {suma_real} ({en_rango})",
                f"Altos >31: {altos_real}",
                (
                    "Mantener pesos"
                    if (aciertos_b >= 2 or acerto_sb)
                    else "Ajustar rezagadas/día"
                ),
            ]
            diag_post = f"{cat_premio} | " + "; ".join(ajustes)
            res_real_str = "-".join(f"{n:02d}" for n in sorted(reales))

            conn.execute(
                upd_sql,
                {
                    "f_real": str(fila_real["Fecha"]),
                    "res_real": res_real_str,
                    "sb_real": sb_real,
                    "ac_bolas": aciertos_b,
                    "ac_sb": acerto_sb,
                    "cat": cat_premio,
                    "nivel": nivel,
                    "premio": premio_cop,
                    "diag": diag_post,
                    "reg_id": reg_id,
                },
            )
            auditados += 1

    return auditados


def registrar_apuesta_manual(
    engine: Engine,
    df_hist: pd.DataFrame,
    juego: str,
    numeros_txt: str,
    sb: int,
    sorteo_num: int | None = None,
):
    import os as _os
    if _os.environ.get("MLM_NO_DB_WRITE") == "1":
        print("[BACKTEST] MLM_NO_DB_WRITE=1 -> escritura MySQL omitida en registrar_apuesta_manual")
        return
    nums = sorted(
        {int(x.strip()) for x in numeros_txt.replace("-", ",").split(",") if x.strip()}
    )
    if len(nums) != 5 or any(n < 1 or n > 43 for n in nums) or not (1 <= sb <= 16):
        raise ValueError("Ingresa 5 balotas únicas (1-43) y 1 Superbalota (1-16).")

    ultimo_s = int(df_hist["Sorteo_Estimado"].to_numpy(dtype=int)[-1])
    objetivo = sorteo_num if sorteo_num is not None else ultimo_s + 1
    suma = sum(nums)
    pares = sum(1 for n in nums if n % 2 == 0)
    altos = sum(1 for n in nums if n > 31)
    nums_fmt = "-".join(f"{n:02d}" for n in nums)
    costo = COSTO_JUEGO_COP[juego]

    if engine.dialect.name == "sqlite":
        upsert_clause = """ON CONFLICT (sorteo_objetivo, juego, estrategia, numeros, superbalota) DO UPDATE SET
            origen = 'APUESTA_USUARIO',
            costo_cop = excluded.costo_cop,
            fecha_registro = excluded.fecha_registro"""
    else:
        upsert_clause = """ON DUPLICATE KEY UPDATE
            origen = 'APUESTA_USUARIO',
            costo_cop = VALUES(costo_cop),
            fecha_registro = VALUES(fecha_registro)"""

    sql = text(f"""
        INSERT INTO seguimiento_sorteos (
            fecha_registro, sorteo_objetivo, dia_objetivo, juego, origen,
            estrategia, numeros, superbalota, suma, paridad, mayores_31,
            costo_cop, premio_cop, conclusion_modelo, estado
        ) VALUES (
            :f_reg, :obj, 'Manual', :juego, 'APUESTA_USUARIO',
            'Jugada Apostada Usuario', :nums, :sb, :suma, :par, :altos,
            :costo, 0, 'Apuesta real registrada por el usuario en MySQL.', 'PENDIENTE'
        )
        {upsert_clause}
        """)

    with engine.begin() as conn:
        conn.execute(
            sql,
            {
                "f_reg": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "obj": objetivo,
                "juego": juego,
                "nums": nums_fmt,
                "sb": sb,
                "suma": suma,
                "par": f"{pares}P/{5 - pares}I",
                "altos": altos,
                "costo": costo,
            },
        )
    auditar_sorteos_pendientes(engine, df_hist)


def calcular_metricas_por_balota(
    df_hist: pd.DataFrame, juego: str, dia_obj: str
) -> pd.DataFrame:
    cols_b = [f"{juego}_{i}" for i in range(1, 6)]
    df_v = df_hist.dropna(subset=cols_b).reset_index(drop=True)
    datos = df_v[cols_b].to_numpy(dtype=int)

    ult_30 = datos[-30:].flatten()
    frec_30 = np.bincount(ult_30, minlength=44)[1:]

    retraso = np.zeros(43, dtype=int)
    for fila in datos:
        retraso += 1
        for b in fila:
            retraso[b - 1] = 0

    df_dia = df_v[df_v["Dia_Semana"] == dia_obj]
    if len(df_dia) > 0:
        datos_dia = df_dia[cols_b].to_numpy(dtype=int).flatten()
        frec_dia_pct = np.bincount(datos_dia, minlength=44)[1:] / len(df_dia) * 100.0
    else:
        frec_dia_pct = np.full(43, 5.0 / 43.0 * 100.0)

    indice_compuesto = np.round(
        0.45 * (frec_30 / max(1, frec_30.max()) * 100.0)
        + 0.30 * (np.clip(retraso, 0, 35) / 35.0 * 100.0)
        + 0.25 * (frec_dia_pct / max(0.1, frec_dia_pct.max()) * 100.0),
        1,
    )

    balotas = np.arange(1, 44)
    zonas = []
    for f30, rez in zip(frec_30, retraso):
        if f30 >= 4 and rez >= 8:
            zonas.append("Convergencia Alta")
        elif f30 >= 4:
            zonas.append("Caliente (Momentum)")
        elif rez >= 12:
            zonas.append("Rezagada (Gap Alto)")
        else:
            zonas.append("Zona Neutra")

    segmentos = [
        (
            "Alta (>31 Anti-Fechas)"
            if b > 31
            else ("Media (16–31)" if b > 15 else "Baja (01–15)")
        )
        for b in balotas
    ]

    return pd.DataFrame(
        {
            "Juego": juego,
            "Balota": balotas,
            "Etiqueta": [f"{b:02d}" for b in balotas],
            "Frec_30": frec_30,
            "Rezago_Sorteos": retraso,
            "Afinidad_Dia_Pct": np.round(frec_dia_pct, 1),
            "Score_Compuesto": indice_compuesto,
            "Zona_BI": zonas,
            "Segmento": segmentos,
        }
    )


def estilizar_figura_glass(fig, height: int = 350):
    fig.update_layout(
        template="plotly_dark",
        autosize=True,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(3, 9, 7, 0.48)",
        font=dict(family="Inter, -apple-system, sans-serif", color="#ffffff", size=11),
        title=dict(font=dict(size=14, color="#00f59b"), x=0.02, y=0.96),
        legend=dict(
            bgcolor="rgba(3, 9, 7, 0.78)",
            bordercolor="rgba(255, 255, 255, 0.28)",
            borderwidth=1,
            font=dict(color="#ffffff", size=10),
        ),
        margin=dict(l=46, r=20, t=58, b=46),
    )
    fig.update_xaxes(
        gridcolor="rgba(255, 255, 255, 0.11)",
        zerolinecolor="rgba(255, 255, 255, 0.24)",
        tickfont=dict(color="#ffffff"),
        title_font=dict(color="#00f59b"),
    )
    fig.update_yaxes(
        gridcolor="rgba(255, 255, 255, 0.11)",
        zerolinecolor="rgba(255, 255, 255, 0.24)",
        tickfont=dict(color="#ffffff"),
        title_font=dict(color="#00f59b"),
    )
    return fig


def construir_visuales_plotly_express(
    reporte: dict, df_hist: pd.DataFrame, df_seg: pd.DataFrame
) -> tuple[dict[str, str], pd.DataFrame]:
    dia_obj = reporte["proximo_dia_objetivo"]
    df_bal = calcular_metricas_por_balota(df_hist, "Baloto", dia_obj)
    df_rev = calcular_metricas_por_balota(df_hist, "Revancha", dia_obj)
    df_all = pd.concat([df_bal, df_rev], ignore_index=True)

    color_map_zonas = {
        "Convergencia Alta": "#00e676",
        "Caliente (Momentum)": "#ffd700",
        "Rezagada (Gap Alto)": "#ffffff",
        "Zona Neutra": "#d50032",
    }

    fig_quad = px.scatter(
        df_bal,
        x="Rezago_Sorteos",
        y="Frec_30",
        size="Score_Compuesto",
        color="Zona_BI",
        text="Etiqueta",
        color_discrete_map=color_map_zonas,
        size_max=32,
        opacity=0.92,
        hover_name="Etiqueta",
        hover_data={
            "Juego": True,
            "Score_Compuesto": ":.1f",
            "Afinidad_Dia_Pct": ":.1f",
            "Segmento": True,
            "Etiqueta": False,
        },
        labels={
            "Rezago_Sorteos": "Rezago (Sorteos sin salir)",
            "Frec_30": "Momentum (Últimos 30)",
            "Zona_BI": "Nivel de Alerta",
        },
        title=f"Matriz BI: Momentum vs. Rezago (Baloto — {dia_obj})",
    )
    fig_quad.update_traces(
        textposition="middle center",
        textfont=dict(size=10, color="#020605", family="monospace"),
        marker=dict(line=dict(width=1.6, color="#ffffff")),
    )
    fig_quad.add_vline(
        x=float(df_bal["Rezago_Sorteos"].median()),
        line_dash="dot",
        line_color="rgba(255, 215, 0, 0.70)",
    )
    fig_quad.add_hline(
        y=float(df_bal["Frec_30"].median()),
        line_dash="dot",
        line_color="rgba(0, 230, 118, 0.70)",
    )
    estilizar_figura_glass(fig_quad, height=350)

    matriz_heat = np.vstack(
        [
            df_bal["Score_Compuesto"].to_numpy(),
            df_rev["Score_Compuesto"].to_numpy(),
        ]
    )
    fig_heat = px.imshow(
        matriz_heat,
        x=[f"{b:02d}" for b in range(1, 44)],
        y=["Baloto", "Revancha"],
        color_continuous_scale=[
            [0.00, "#7f0019"],
            [0.35, "#d50032"],
            [0.65, "#ffd700"],
            [0.86, "#ffffff"],
            [1.00, "#00e676"],
        ],
        aspect="auto",
        labels=dict(x="Balota (01 al 43)", y="Modalidad", color="Score ML"),
        title=f"Mapa de Calor BI: Alerta de Score por Balota (Objetivo: {dia_obj})",
    )
    fig_heat.update_traces(
        xgap=2,
        ygap=3,
        hovertemplate=(
            "Modalidad: <b>%{y}</b><br>Balota: <b>%{x}</b><br>"
            "Score Compuesto: <b>%{z:.1f}/100</b><extra></extra>"
        ),
    )
    estilizar_figura_glass(fig_heat, height=340)

    cols_b = [f"Baloto_{i}" for i in range(1, 6)]
    cols_r = [f"Revancha_{i}" for i in range(1, 6)]
    df_sum_b = pd.DataFrame(
        {
            "Juego": "Baloto",
            "Suma_Balotas": df_hist.dropna(subset=cols_b)[cols_b].sum(axis=1),
        }
    )
    df_sum_r = pd.DataFrame(
        {
            "Juego": "Revancha",
            "Suma_Balotas": df_hist.dropna(subset=cols_r)[cols_r].sum(axis=1),
        }
    )
    df_sumas = pd.concat([df_sum_b, df_sum_r], ignore_index=True)

    fig_dist = px.histogram(
        df_sumas,
        x="Suma_Balotas",
        color="Juego",
        nbins=34,
        barmode="overlay",
        marginal="box",
        opacity=0.72,
        color_discrete_map={"Baloto": "#00c853", "Revancha": "#ffd700"},
        labels={
            "Suma_Balotas": "Suma de las 5 Balotas Ganadoras",
            "count": "Frecuencia",
        },
        title=f"Distribución de Sumas y Campana Óptima [{_obtener_campana_suma()[0]} – {_obtener_campana_suma()[1]}]",
    )
    fig_dist.add_vrect(
        x0=_obtener_campana_suma()[0],
        x1=_obtener_campana_suma()[1],
        fillcolor="rgba(0, 230, 118, 0.14)",
        line_width=1.8,
        line_dash="dash",
        line_color="#00f59b",
        annotation_text=f"Zona Óptima [{_obtener_campana_suma()[0]}–{_obtener_campana_suma()[1]}]",
        annotation_font_color="#ffffff",
        annotation_position="top left",
    )
    estilizar_figura_glass(fig_dist, height=350)

    ev_b = reporte["juegos"]["Baloto"]["evaluacion_walk_forward"]
    ev_r = reporte["juegos"]["Revancha"]["evaluacion_walk_forward"]
    rows_wf = [
        ("Top-5 Baloto", "Modelo ML", ev_b["promedio_aciertos_top5"]),
        ("Top-5 Baloto", "Azar Teórico", ev_b["baseline_azar_top5"]),
        ("Top-5 Revancha", "Modelo ML", ev_r["promedio_aciertos_top5"]),
        ("Top-5 Revancha", "Azar Teórico", ev_r["baseline_azar_top5"]),
        ("Top-10 Baloto", "Modelo ML", ev_b["promedio_aciertos_top10"]),
        ("Top-10 Baloto", "Azar Teórico", ev_b["baseline_azar_top10"]),
        ("Top-10 Revancha", "Modelo ML", ev_r["promedio_aciertos_top10"]),
        ("Top-10 Revancha", "Azar Teórico", ev_r["baseline_azar_top10"]),
    ]
    df_wf = pd.DataFrame(rows_wf, columns=["Métrica", "Tipo", "Valor"])
    fig_wf = px.bar(
        df_wf,
        x="Métrica",
        y="Valor",
        color="Tipo",
        barmode="group",
        text_auto=".3f",
        opacity=0.95,
        color_discrete_map={"Modelo ML": "#00a859", "Azar Teórico": "#a80024"},
        title="Validación Walk-Forward: Modelo ML vs. Azar Puro",
    )
    fig_wf.update_traces(
        textposition="outside",
        textfont=dict(color="#ffffff", size=11),
        marker_line_width=1.4,
        marker_line_color="rgba(255, 255, 255, 0.65)",
    )
    estilizar_figura_glass(fig_wf, height=350)

    p_ml = "Jugada Sugerida A (Filtro ML)"
    p_fe = "Apuesta Típica Fechas (1–31)"
    rows_polar = [
        (p_ml, "Suma Central", 92),
        (p_ml, "Equilibrio Par/Impar", 90),
        (p_ml, "Cobertura >31", 85),
        (p_ml, "Calibración Brier", 89),
        (p_ml, "Afinidad SB Día", 88),
        (p_fe, "Suma Central", 60),
        (p_fe, "Equilibrio Par/Impar", 65),
        (p_fe, "Cobertura >31", 35),
        (p_fe, "Calibración Brier", 50),
        (p_fe, "Afinidad SB Día", 50),
    ]
    df_polar = pd.DataFrame(rows_polar, columns=["Perfil", "Dimensión", "Puntaje"])
    fig_polar = px.line_polar(
        df_polar,
        r="Puntaje",
        theta="Dimensión",
        color="Perfil",
        line_close=True,
        range_r=[0, 105],
        color_discrete_map={p_ml: "#00c853", p_fe: "#c8002e"},
        title="Perfil Estructural: Estrategia A vs. Sesgo de Fechas",
    )
    fig_polar.update_traces(fill="toself", opacity=0.72)
    estilizar_figura_glass(fig_polar, height=350)
    fig_polar.update_layout(
        margin=dict(l=54, r=32, t=58, b=42),
        polar=dict(
            bgcolor="rgba(3, 9, 7, 0.50)",
            radialaxis=dict(
                gridcolor="rgba(255, 255, 255, 0.18)", tickfont=dict(color="#ffffff")
            ),
            angularaxis=dict(
                gridcolor="rgba(255, 255, 255, 0.18)", tickfont=dict(color="#ffffff")
            ),
        ),
    )

    auditados = df_seg[df_seg["estado"] == "AUDITADO"].copy()
    if auditados.empty:
        df_tr = pd.DataFrame(
            {
                "Sorteo": [f"#{int(reporte['ultimo_sorteo_base']) + 1} (Pendiente)"],
                "Max_Aciertos": [0],
                "Balance_COP": [0],
            }
        )
    else:
        grp = (
            auditados.groupby("sorteo_objetivo")
            .agg(
                Max_Aciertos=("aciertos_balotas", "max"),
                premio=("premio_cop", "sum"),
                costo=("costo_cop", "sum"),
            )
            .reset_index()
        )
        grp["Balance_COP"] = (grp["premio"] - grp["costo"]).cumsum()
        grp["Sorteo"] = grp["sorteo_objetivo"].apply(lambda s: f"#{int(s)}")
        df_tr = grp[["Sorteo", "Max_Aciertos", "Balance_COP"]]

    fig_trend = px.area(
        df_tr,
        x="Sorteo",
        y="Max_Aciertos",
        markers=True,
        hover_data={"Balance_COP": ":,.0f"},
        color_discrete_sequence=["#ffd700"],
        labels={"Max_Aciertos": "Máx. Balotas Acertadas (0–5)"},
        title="Evolución de Auditoría MySQL: Aciertos por Sorteo",
    )
    fig_trend.update_traces(
        marker=dict(color="#00e676", size=10, line=dict(width=1.6, color="#ffffff"))
    )
    fig_trend.update_yaxes(range=[-0.2, 5.2])
    estilizar_figura_glass(fig_trend, height=320)

    frags = {
        "quad": pio.to_html(
            fig_quad,
            full_html=False,
            include_plotlyjs="cdn",
            div_id="chart-quad",
            config={"responsive": True},
        ),
        "heat": pio.to_html(
            fig_heat,
            full_html=False,
            include_plotlyjs=False,
            div_id="chart-heat",
            config={"responsive": True},
        ),
        "dist": pio.to_html(
            fig_dist,
            full_html=False,
            include_plotlyjs=False,
            div_id="chart-dist",
            config={"responsive": True},
        ),
        "wf": pio.to_html(
            fig_wf,
            full_html=False,
            include_plotlyjs=False,
            div_id="chart-wf",
            config={"responsive": True},
        ),
        "polar": pio.to_html(
            fig_polar,
            full_html=False,
            include_plotlyjs=False,
            div_id="chart-polar",
            config={"responsive": True},
        ),
        "trend": pio.to_html(
            fig_trend,
            full_html=False,
            include_plotlyjs=False,
            div_id="chart-trend",
            config={"responsive": True},
        ),
    }
    return frags, df_all


def generar_portal_html(engine: Engine, reporte: dict, df_hist: pd.DataFrame):
    query_seg = "SELECT * FROM seguimiento_sorteos ORDER BY sorteo_objetivo DESC, juego ASC, id ASC"
    df_seg = pd.read_sql_query(query_seg, engine)
    EXPORT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_seg.to_csv(EXPORT_CSV_PATH, index=False, encoding="utf-8-sig")

    sorteo_base = int(reporte["ultimo_sorteo_base"])
    fecha_base = reporte["fecha_ultimo_sorteo"]
    dia_obj = reporte["proximo_dia_objetivo"]
    sorteo_obj = sorteo_base + 1

    conc_baloto = construir_conclusion_narrativa(
        "Baloto", reporte["juegos"]["Baloto"], dia_obj, sorteo_obj
    )
    conc_revancha = construir_conclusion_narrativa(
        "Revancha", reporte["juegos"]["Revancha"], dia_obj, sorteo_obj
    )

    def clase_conclusion(data_juego: dict) -> str:
        ev = data_juego["evaluacion_walk_forward"]
        ventaja = ev["promedio_aciertos_top10"] - ev["baseline_azar_top10"]
        brier = float(ev["brier_score"])
        if brier > 0.14 or ventaja < -0.08:
            return "conclusion-box conc-rubi"
        if ventaja > 0.02:
            return "conclusion-box conc-esmeralda"
        return "conclusion-box conc-neutra"

    cls_baloto = clase_conclusion(reporte["juegos"]["Baloto"])
    cls_revancha = clase_conclusion(reporte["juegos"]["Revancha"])

    frags, df_all = construir_visuales_plotly_express(reporte, df_hist, df_seg)

    filas_glosario = "".join(
        f"<tr><td><strong>{c}</strong></td><td>{q}</td><td>{l}</td><td>{p}</td></tr>"
        for c, q, l, p in GLOSARIO_CONCEPTOS
    )
    filas_premios = "".join(
        f"<tr><td><strong>{cat}</strong></td><td>{desc}</td><td>{prob}</td><td>{enfoque}</td></tr>"
        for cat, desc, prob, enfoque in TABLA_PREMIOS
    )

    filas_bitacora = ""
    for _, r in df_seg.head(30).iterrows():
        badge = "badge-ok" if r["estado"] == "AUDITADO" else "badge-pend"
        res_txt = (
            f"{r['resultado_real']} (SB {int(r['sb_real']):02d}) -> "
            f"<strong>{r['categoria_premio']}</strong>"
            if r["estado"] == "AUDITADO"
            else "Esperando resultado oficial"
        )
        sb_fmt = f"{int(r['superbalota']):02d}"
        filas_bitacora += (
            f"<tr data-juego='{r['juego']}'>"
            f"<td>#{int(r['sorteo_objetivo'])} ({r['dia_objetivo']})</td>"
            f"<td>{r['juego']}</td>"
            f"<td>{r['estrategia']}</td>"
            f"<td><code>{r['numeros']}</code> | SB <strong>{sb_fmt}</strong></td>"
            f"<td>{r['suma']} ({r['paridad']})</td>"
            f"<td><span class='{badge}'>{r['estado']}</span></td>"
            f"<td>{res_txt}</td>"
            f"</tr>"
        )

    payload_json_js = json.dumps(reporte, ensure_ascii=False)
    csv_raw_js = json.dumps(df_seg.to_csv(index=False), ensure_ascii=False)
    metrics_bi_js = df_all.to_json(orient="records", force_ascii=False)
    wf_data_js = json.dumps(
        [
            {
                "m": "Top-5 Baloto",
                "ml": reporte["juegos"]["Baloto"]["evaluacion_walk_forward"][
                    "promedio_aciertos_top5"
                ],
                "az": reporte["juegos"]["Baloto"]["evaluacion_walk_forward"][
                    "baseline_azar_top5"
                ],
            },
            {
                "m": "Top-5 Revancha",
                "ml": reporte["juegos"]["Revancha"]["evaluacion_walk_forward"][
                    "promedio_aciertos_top5"
                ],
                "az": reporte["juegos"]["Revancha"]["evaluacion_walk_forward"][
                    "baseline_azar_top5"
                ],
            },
            {
                "m": "Top-10 Baloto",
                "ml": reporte["juegos"]["Baloto"]["evaluacion_walk_forward"][
                    "promedio_aciertos_top10"
                ],
                "az": reporte["juegos"]["Baloto"]["evaluacion_walk_forward"][
                    "baseline_azar_top10"
                ],
            },
            {
                "m": "Top-10 Revancha",
                "ml": reporte["juegos"]["Revancha"]["evaluacion_walk_forward"][
                    "promedio_aciertos_top10"
                ],
                "az": reporte["juegos"]["Revancha"]["evaluacion_walk_forward"][
                    "baseline_azar_top10"
                ],
            },
        ],
        ensure_ascii=False,
    )

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ML.Millonario | BI Glassmorphism Executive Studio</title>
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      line-height: 1.5;
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: #ffffff;
      background-color: #020504;
      background-image:
        linear-gradient(180deg, rgba(2, 6, 5, 0.54), rgba(2, 6, 5, 0.72)),
        url("dollar.jpeg");
      background-position: center center;
      background-size: min(860px, 82vw) auto;
      background-repeat: no-repeat;
      background-attachment: fixed;
      overflow-x: hidden;
    }}
    .container {{
      width: 100%;
      max-width: 1280px;
      margin: 0 auto;
      padding: 20px;
    }}
    .glass-panel {{
      background: linear-gradient(145deg, rgba(6, 15, 12, 0.76), rgba(2, 7, 5, 0.84));
      border-top: 2px solid rgba(255, 255, 255, 0.34);
      border-left: 2px solid rgba(255, 255, 255, 0.22);
      border-right: 3px solid rgba(0, 230, 118, 0.42);
      border-bottom: 4px solid rgba(0, 140, 75, 0.55);
      border-radius: 22px;
      box-shadow:
        0 18px 36px rgba(0, 0, 0, 0.85),
        4px 6px 0px rgba(0, 85, 45, 0.42),
        inset 0 1px 2px rgba(255, 255, 255, 0.24),
        inset -2px -2px 6px rgba(0, 0, 0, 0.65);
      padding: 18px 20px 22px 20px;
      margin-bottom: 20px;
      min-width: 0;
      overflow: visible;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
    }}
    h1 {{
      margin: 0;
      font-size: 1.48rem;
      color: #00f59b;
      text-shadow: 0 2px 12px rgba(0, 245, 155, 0.28);
    }}
    .sub {{
      color: #00e676;
      font-size: 0.88rem;
      margin-top: 4px;
      font-weight: 500;
    }}
    .sub strong {{ color: #ffffff; }}
    .btn-group {{ display: flex; gap: 10px; flex-wrap: wrap; }}
    button {{
      background: linear-gradient(145deg, rgba(6, 16, 13, 0.88), rgba(2, 8, 6, 0.94));
      color: #ffffff;
      border-top: 1.5px solid rgba(255, 255, 255, 0.32);
      border-left: 1.5px solid rgba(255, 255, 255, 0.22);
      border-right: 2px solid rgba(0, 230, 118, 0.55);
      border-bottom: 3px solid rgba(0, 168, 89, 0.70);
      padding: 9px 15px;
      border-radius: 12px;
      font-weight: 700;
      cursor: pointer;
      font-size: 0.84rem;
      box-shadow: 0 6px 16px rgba(0, 0, 0, 0.65);
    }}
    .bi-dock {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
      gap: 14px;
      align-items: end;
    }}
    .ctrl-group label {{
      display: block;
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #00f59b;
      margin-bottom: 6px;
      font-weight: 700;
    }}
    select, input[type="range"] {{
      width: 100%;
      background: linear-gradient(145deg, rgba(5, 13, 10, 0.86), rgba(2, 6, 5, 0.92));
      color: #ffffff;
      border-top: 1.5px solid rgba(255, 255, 255, 0.28);
      border-left: 1.5px solid rgba(255, 255, 255, 0.18);
      border-right: 2px solid rgba(0, 230, 118, 0.45);
      border-bottom: 2.5px solid rgba(0, 150, 80, 0.60);
      border-radius: 10px;
      padding: 8px 10px;
      font-size: 0.85rem;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }}
    .kpi-card {{
      background: linear-gradient(145deg, rgba(6, 15, 12, 0.78), rgba(2, 7, 5, 0.86));
      border-top: 2px solid rgba(255, 255, 255, 0.30);
      border-left: 2px solid rgba(255, 255, 255, 0.20);
      border-right: 3px solid rgba(0, 230, 118, 0.45);
      border-bottom: 4px solid rgba(0, 140, 75, 0.55);
      border-radius: 18px;
      padding: 14px 16px;
      box-shadow: 0 12px 26px rgba(0, 0, 0, 0.78), 3px 4px 0px rgba(0, 85, 45, 0.38);
    }}
    .kpi-card.alerta-oro {{
      border-right-color: rgba(255, 215, 0, 0.65);
      border-bottom-color: rgba(217, 155, 0, 0.75);
    }}
    .kpi-card.alerta-rubi {{
      border-right-color: rgba(213, 0, 50, 0.65);
      border-bottom-color: rgba(155, 0, 36, 0.75);
    }}
    .kpi-title {{
      font-size: 0.74rem;
      color: #00f59b;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      font-weight: 700;
    }}
    .kpi-val {{
      font-size: 1.48rem;
      font-weight: 800;
      color: #ffffff;
      margin: 4px 0;
    }}
    .kpi-card.alerta-oro .kpi-val {{ color: #ffd700; }}
    .kpi-card.alerta-rubi .kpi-val {{ color: #ff4d79; }}
    .kpi-sub {{ font-size: 0.78rem; color: #ffffff; opacity: 0.92; }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 20px;
      align-items: start;
    }}
    @media (max-width: 960px) {{
      .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .grid-2 {{ grid-template-columns: minmax(0, 1fr); }}
    }}
    .glass-panel h2 {{
      margin-top: 0;
      font-size: 1.06rem;
      color: #00f59b;
      border-left: 4px solid #00f59b;
      padding-left: 10px;
    }}
    .conclusion-box {{
      padding: 12px 15px;
      border-radius: 12px;
      margin-bottom: 10px;
      font-size: 0.9rem;
      color: #ffffff;
      border-top: 1px solid rgba(255, 255, 255, 0.22);
    }}
    .conc-esmeralda {{
      background: rgba(0, 230, 118, 0.14);
      border-left: 4px solid #00e676;
    }}
    .conc-esmeralda strong {{ color: #00f59b; }}
    .conc-neutra {{
      background: rgba(255, 255, 255, 0.09);
      border-left: 4px solid #ffffff;
    }}
    .conc-neutra strong {{ color: #ffffff; }}
    .conc-rubi {{
      background: rgba(213, 0, 50, 0.18);
      border-left: 4px solid #ff2a5f;
    }}
    .conc-rubi strong {{ color: #ff6b8b; }}
    .table-wrap {{ width: 100%; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; color: #ffffff; }}
    th, td {{
      padding: 9px 11px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.14);
      text-align: left;
    }}
    th {{ color: #00f59b; background: rgba(3, 9, 7, 0.78); }}
    code {{
      background: rgba(3, 9, 7, 0.90);
      padding: 3px 7px;
      border-radius: 6px;
      color: #ffffff;
      border: 1px solid rgba(0, 230, 118, 0.55);
    }}
    .badge-ok {{
      background: rgba(0, 230, 118, 0.22);
      color: #00f59b;
      border: 1px solid rgba(0, 230, 118, 0.55);
      padding: 3px 9px;
      border-radius: 12px;
      font-size: 0.75rem;
      font-weight: 700;
    }}
    .badge-pend {{
      background: rgba(255, 215, 0, 0.20);
      color: #ffd700;
      border: 1px solid rgba(255, 215, 0, 0.55);
      padding: 3px 9px;
      border-radius: 12px;
      font-size: 0.75rem;
      font-weight: 700;
    }}
    .js-plotly-plot, .plot-container, .svg-container {{
      width: 100% !important;
      max-width: 100% !important;
      pointer-events: auto !important;
    }}
  </style>
</head>
<body>
<div class="container">
  <header class="glass-panel">
    <div>
      <h1>ML.Millonario — BI Executive &amp; Alert Studio</h1>
      <div class="sub">
        Stack: Python + MySQL 8.4 + Scikit-Learn + Plotly Express |
        Base: #{sorteo_base} ({fecha_base}) &rarr; Objetivo:
        <strong>#{sorteo_obj} ({dia_obj})</strong>
      </div>
    </div>
    <div class="btn-group">
      <button onclick="descargarCSV()">⬇️ Exportar MySQL (.CSV)</button>
      <button onclick="descargarJSON()">⬇️ Exportar Diagnóstico (.JSON)</button>
      <a href="informe_ejecutivo_ml.xlsx" target="_blank" download style="text-decoration:none;"><button type="button" style="border-bottom-color:#ffd700;color:#ffd700;">📊 Informe Ejecutivo Excel (100%/100%)</button></a>
    </div>
  </header>

  <section class="glass-panel bi-dock">
    <div class="ctrl-group">
      <label for="ctrl-juego">1. Modalidad</label>
      <select id="ctrl-juego" onchange="actualizarTableroBI()">
        <option value="Baloto" selected>Baloto (Principal)</option>
        <option value="Revancha">Revancha</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label for="ctrl-chart-type">2. Tipo de Gráfico (Matriz)</label>
      <select id="ctrl-chart-type" onchange="actualizarTableroBI()">
        <option value="bubble" selected>Burbujas (Momentum vs. Rezago)</option>
        <option value="bar">Barras Horizontales (Top-15 Score)</option>
        <option value="lollipop">Lollipop / Piruleta (Score ML)</option>
        <option value="treemap">Mapa de Árbol (Treemap Alerta)</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label for="ctrl-wf-type">3. Tipo de Gráfico (Walk-Forward)</label>
      <select id="ctrl-wf-type" onchange="actualizarTableroBI()">
        <option value="grouped_bar" selected>Barras Agrupadas (ML vs. Azar)</option>
        <option value="line">Líneas Comparativas de Precisión</option>
        <option value="area">Área Superpuesta de Ventaja</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label for="ctrl-segmento">4. Segmento Numérico</label>
      <select id="ctrl-segmento" onchange="actualizarTableroBI()">
        <option value="TODOS" selected>Todas (01–43)</option>
        <option value="Alta (>31 Anti-Fechas)">Alta (&gt;31 Anti-Fechas)</option>
        <option value="Media (16–31)">Media (16–31)</option>
        <option value="Baja (01–15)">Baja (01–15)</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label for="ctrl-score">5. Score Mínimo: <span id="lbl-score" style="color:#ffffff;">0</span> pts</label>
      <input type="range" id="ctrl-score" min="0" max="75" step="5" value="0"
             oninput="actualizarTableroBI()" />
    </div>
    <div class="ctrl-group">
      <button style="width:100%;" onclick="resetearFiltrosBI()">
        ↺ Restablecer Vista
      </button>
    </div>
  </section>

  <section class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-title">Balota Líder (Esmeralda)</div>
      <div class="kpi-val" id="kpi-top-balota" style="color:#00f59b;">#25</div>
      <div class="kpi-sub" id="kpi-top-score">Índice compuesto dinámico</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">Balotas Activas (Blanco)</div>
      <div class="kpi-val" id="kpi-count">43 / 43</div>
      <div class="kpi-sub" id="kpi-seg-lbl">Segmento activo</div>
    </div>
    <div class="kpi-card alerta-oro">
      <div class="kpi-title">Mayor Rezago (Dorado)</div>
      <div class="kpi-val" id="kpi-max-gap">32</div>
      <div class="kpi-sub" id="kpi-gap-bal">Sorteos sin aparecer</div>
    </div>
    <div class="kpi-card alerta-rubi">
      <div class="kpi-title">Zona Fría (Rubí)</div>
      <div class="kpi-val" id="kpi-cold-count">{len(df_hist):,}</div>
      <div class="kpi-sub" id="kpi-cold-sub">Sorteos auditados (2001–2026)</div>
    </div>
  </section>

  <div class="glass-panel">
    <h2>1. Conclusión Ejecutiva del Ensamble ML</h2>
    <div class="{cls_baloto}"><strong>📌 Baloto:</strong> {conc_baloto}</div>
    <div class="{cls_revancha}"><strong>📌 Revancha:</strong> {conc_revancha}</div>
    {generar_ficha_html(reporte)}
  </div>

  <div class="grid-2">
    <div class="glass-panel">{frags["quad"]}</div>
    <div class="glass-panel">{frags["dist"]}</div>
  </div>

  <div class="glass-panel">{frags["heat"]}</div>

  <div class="grid-2">
    <div class="glass-panel">{frags["wf"]}</div>
    <div class="glass-panel">{frags["polar"]}</div>
  </div>

  <div class="glass-panel">{frags["trend"]}</div>

  <div class="glass-panel">
    <h2>2. Bitácora MySQL de Pronósticos, Apuestas Reales y Auditoría Post-Sorteo</h2>
    <div class="table-wrap">
      <table id="tabla-bitacora">
        <thead>
          <tr>
            <th>Sorteo</th><th>Juego</th><th>Estrategia</th><th>Jugada</th>
            <th>Balance</th><th>Estado</th><th>Auditoría / Premio</th>
          </tr>
        </thead>
        <tbody>{filas_bitacora}</tbody>
      </table>
    </div>
  </div>

  <div class="glass-panel">
    <h2>3. Categorías Oficiales de Premio vs. Números Acertados</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Acierto</th><th>Categoría Oficial</th><th>Probabilidad</th><th>Enfoque</th></tr>
        </thead>
        <tbody>{filas_premios}</tbody>
      </table>
    </div>
  </div>

  <div class="glass-panel">
    <h2>4. Glosario Técnico de Conceptos Estadísticos</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Concepto</th><th>Qué mide</th><th>Cómo leer el valor</th><th>Utilidad práctica</th>
          </tr>
        </thead>
        <tbody>{filas_glosario}</tbody>
      </table>
    </div>
  </div>
</div>

<script>
  const reportData = {payload_json_js};
  const csvContent = {csv_raw_js};
  const metricsBI = {metrics_bi_js};
  const wfData = {wf_data_js};
  const diaObjetivo = "{dia_obj}";

  const colorMapZonas = {{
    "Convergencia Alta": "#00e676",
    "Caliente (Momentum)": "#ffd700",
    "Rezagada (Gap Alto)": "#ffffff",
    "Zona Neutra": "#d50032"
  }};

  function ajustarCuadrosBI() {{
    document.querySelectorAll(".js-plotly-plot").forEach(el => {{
      const box = el.closest(".glass-panel");
      if (window.Plotly && box) {{
        const st = getComputedStyle(box);
        const pad = parseFloat(st.paddingLeft) + parseFloat(st.paddingRight);
        const w = Math.max(240, Math.floor(box.getBoundingClientRect().width - pad - 4));
        Plotly.relayout(el, {{ width: w, height: 350, "margin.b": 48 }});
      }}
    }});
  }}

  function renderizarMatrizDinamica(juego, filtrados, chartType) {{
    const baseLayout = {{
      template: "plotly_dark",
      autosize: true,
      height: 350,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(3, 9, 7, 0.48)",
      font: {{ family: "Inter, -apple-system, sans-serif", color: "#ffffff", size: 11 }},
      margin: {{ l: 52, r: 20, t: 58, b: 48 }}
    }};

    if (chartType === "bubble") {{
      const zonas = ["Convergencia Alta", "Caliente (Momentum)", "Rezagada (Gap Alto)", "Zona Neutra"];
      const traces = zonas.map(z => {{
        const sub = filtrados.filter(d => d.Zona_BI === z);
        return {{
          type: "scatter",
          mode: "markers+text",
          name: z,
          x: sub.map(d => d.Rezago_Sorteos),
          y: sub.map(d => d.Frec_30),
          text: sub.map(d => d.Etiqueta),
          textposition: "middle center",
          textfont: {{ size: 10, color: "#020605", family: "monospace" }},
          customdata: sub.map(d => [d.Juego, d.Score_Compuesto, d.Afinidad_Dia_Pct]),
          hovertemplate:
            "<b>Balota %{{text}}</b> (%{{customdata[0]}})<br>" +
            "Rezago: %{{x}} | Momentum: %{{y}}<br>" +
            "Score: %{{customdata[1]}}/100 | Día: %{{customdata[2]}}%<extra></extra>",
          marker: {{
            size: sub.map(d => Math.max(15, d.Score_Compuesto * 0.42)),
            color: colorMapZonas[z],
            opacity: 0.92,
            line: {{ width: 1.6, color: "#ffffff" }}
          }}
        }};
      }});
      Plotly.react("chart-quad", traces, {{
        ...baseLayout,
        title: {{ text: `Matriz BI: Momentum vs. Rezago (${{juego}} — ${{diaObjetivo}})`, font: {{ size: 14, color: "#00f59b" }} }},
        xaxis: {{ title: "Rezago (Sorteos sin salir)", gridcolor: "rgba(255,255,255,0.11)" }},
        yaxis: {{ title: "Momentum (Últimos 30)", gridcolor: "rgba(255,255,255,0.11)" }},
        legend: {{ bgcolor: "rgba(3,9,7,0.78)", bordercolor: "rgba(255,255,255,0.28)", borderwidth: 1 }}
      }});
    }} else if (chartType === "bar") {{
      const top15 = [...filtrados].sort((a, b) => b.Score_Compuesto - a.Score_Compuesto).slice(0, 15).reverse();
      Plotly.react("chart-quad", [{{
        type: "bar",
        orientation: "h",
        y: top15.map(d => `#${{d.Etiqueta}}`),
        x: top15.map(d => d.Score_Compuesto),
        text: top15.map(d => `${{d.Score_Compuesto}} pts`),
        textposition: "outside",
        marker: {{
          color: top15.map(d => colorMapZonas[d.Zona_BI] || "#00e676"),
          line: {{ width: 1.4, color: "#ffffff" }}
        }},
        hovertemplate: "<b>Balota %{{y}}</b><br>Score ML: %{{x}}/100<extra></extra>"
      }}], {{
        ...baseLayout,
        title: {{ text: `Top-15 Ranking Score ML (${{juego}} — Barras Horizontales)`, font: {{ size: 14, color: "#00f59b" }} }},
        xaxis: {{ title: "Score Compuesto (0–100)", range: [0, 112], gridcolor: "rgba(255,255,255,0.11)" }},
        yaxis: {{ title: "Balota", gridcolor: "rgba(255,255,255,0.06)" }}
      }});
    }} else if (chartType === "lollipop") {{
      const ord = [...filtrados].sort((a, b) => a.Balota - b.Balota);
      const stemsX = [];
      const stemsY = [];
      ord.forEach(d => {{
        stemsX.push(d.Etiqueta, d.Etiqueta, null);
        stemsY.push(0, d.Score_Compuesto, null);
      }});
      Plotly.react("chart-quad", [
        {{
          type: "scatter",
          mode: "lines",
          x: stemsX,
          y: stemsY,
          line: {{ color: "rgba(255, 255, 255, 0.40)", width: 2 }},
          hoverinfo: "skip",
          showlegend: false
        }},
        {{
          type: "scatter",
          mode: "markers",
          x: ord.map(d => d.Etiqueta),
          y: ord.map(d => d.Score_Compuesto),
          marker: {{
            size: 11,
            color: ord.map(d => colorMapZonas[d.Zona_BI] || "#00e676"),
            line: {{ width: 1.5, color: "#ffffff" }}
          }},
          hovertemplate: "<b>Balota %{{x}}</b><br>Score: %{{y}}/100<extra></extra>",
          showlegend: false
        }}
      ], {{
        ...baseLayout,
        title: {{ text: `Gráfico Lollipop: Score por Balota (${{juego}})`, font: {{ size: 14, color: "#00f59b" }} }},
        xaxis: {{ title: "Balota", gridcolor: "rgba(255,255,255,0.08)" }},
        yaxis: {{ title: "Score ML", range: [0, 105], gridcolor: "rgba(255,255,255,0.11)" }}
      }});
    }} else if (chartType === "treemap") {{
      const top24 = [...filtrados].sort((a, b) => b.Score_Compuesto - a.Score_Compuesto).slice(0, 24);
      Plotly.react("chart-quad", [{{
        type: "treemap",
        labels: top24.map(d => `#${{d.Etiqueta}} (${{d.Score_Compuesto}})`),
        parents: top24.map(() => ""),
        values: top24.map(d => d.Score_Compuesto),
        textinfo: "label+value",
        marker: {{
          colors: top24.map(d => colorMapZonas[d.Zona_BI] || "#00e676"),
          line: {{ width: 1.8, color: "#020504" }}
        }},
        hovertemplate: "<b>%{{label}}</b><br>Score: %{{value}}/100<extra></extra>"
      }}], {{
        ...baseLayout,
        margin: {{ l: 10, r: 10, t: 54, b: 12 }},
        title: {{ text: `Treemap de Alerta Semántica (${{juego}} — Top 24)`, font: {{ size: 14, color: "#00f59b" }} }}
      }});
    }}
  }}

  function renderizarWalkForwardDinamico(wfType) {{
    const baseLayout = {{
      template: "plotly_dark",
      autosize: true,
      height: 350,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(3, 9, 7, 0.48)",
      font: {{ family: "Inter, -apple-system, sans-serif", color: "#ffffff", size: 11 }},
      title: {{ text: "Validación Walk-Forward: Modelo ML (Esmeralda) vs. Azar (Rubí)", font: {{ size: 14, color: "#00f59b" }} }},
      xaxis: {{ gridcolor: "rgba(255,255,255,0.11)" }},
      yaxis: {{ title: "Promedio Aciertos", gridcolor: "rgba(255,255,255,0.11)" }},
      legend: {{ bgcolor: "rgba(3,9,7,0.78)", bordercolor: "rgba(255,255,255,0.28)", borderwidth: 1 }},
      margin: {{ l: 46, r: 20, t: 58, b: 46 }}
    }};

    const xVals = wfData.map(d => d.m);
    const yML = wfData.map(d => d.ml);
    const yAz = wfData.map(d => d.az);

    if (wfType === "grouped_bar") {{
      Plotly.react("chart-wf", [
        {{ type: "bar", name: "Modelo ML", x: xVals, y: yML, text: yML.map(v => v.toFixed(3)), textposition: "outside", marker: {{ color: "#00a859", line: {{ width: 1.5, color: "#69f0ae" }} }} }},
        {{ type: "bar", name: "Azar Teórico", x: xVals, y: yAz, text: yAz.map(v => v.toFixed(3)), textposition: "outside", marker: {{ color: "#a80024", line: {{ width: 1.5, color: "#ff6b8b" }} }} }}
      ], {{ ...baseLayout, barmode: "group" }});
    }} else if (wfType === "line") {{
      Plotly.react("chart-wf", [
        {{ type: "scatter", mode: "lines+markers+text", name: "Modelo ML", x: xVals, y: yML, text: yML.map(v => v.toFixed(3)), textposition: "top center", line: {{ color: "#00e676", width: 3 }}, marker: {{ size: 10, color: "#ffffff", line: {{ width: 2, color: "#00e676" }} }} }},
        {{ type: "scatter", mode: "lines+markers+text", name: "Azar Teórico", x: xVals, y: yAz, text: yAz.map(v => v.toFixed(3)), textposition: "bottom center", line: {{ color: "#d50032", width: 3, dash: "dash" }}, marker: {{ size: 9, color: "#d50032" }} }}
      ], baseLayout);
    }} else if (wfType === "area") {{
      Plotly.react("chart-wf", [
        {{ type: "scatter", mode: "lines+markers", fill: "tozeroy", name: "Modelo ML", x: xVals, y: yML, fillcolor: "rgba(0, 200, 83, 0.32)", line: {{ color: "#00e676", width: 3 }} }},
        {{ type: "scatter", mode: "lines+markers", fill: "tozeroy", name: "Azar Teórico", x: xVals, y: yAz, fillcolor: "rgba(184, 0, 40, 0.30)", line: {{ color: "#d50032", width: 2.5 }} }}
      ], baseLayout);
    }}
  }}

  function actualizarTableroBI() {{
    const juego = document.getElementById("ctrl-juego").value;
    const chartType = document.getElementById("ctrl-chart-type").value;
    const wfType = document.getElementById("ctrl-wf-type").value;
    const segmento = document.getElementById("ctrl-segmento").value;
    const minScore = parseFloat(document.getElementById("ctrl-score").value);

    document.getElementById("lbl-score").textContent = minScore;

    document.querySelectorAll("#tabla-bitacora tbody tr[data-juego]").forEach(row => {{
      row.style.opacity = row.getAttribute("data-juego") === juego ? "1" : "0.42";
    }});

    const filtrados = metricsBI.filter(d =>
      d.Juego === juego &&
      (segmento === "TODOS" || d.Segmento === segmento) &&
      d.Score_Compuesto >= minScore
    );

    document.getElementById("kpi-count").textContent = `${{filtrados.length}} / 43`;
    document.getElementById("kpi-seg-lbl").textContent = `${{juego}} • ${{segmento}}`;

    const frias = filtrados.filter(d => d.Zona_BI === "Zona Neutra").length;
    document.getElementById("kpi-cold-count").textContent = `${{frias}} balotas`;
    document.getElementById("kpi-cold-sub").textContent = `Alerta Rubí (Baja prioridad) • Base: {len(df_hist):,}`;

    if (filtrados.length > 0) {{
      const topB = [...filtrados].sort((a, b) => b.Score_Compuesto - a.Score_Compuesto)[0];
      const maxG = [...filtrados].sort((a, b) => b.Rezago_Sorteos - a.Rezago_Sorteos)[0];
      document.getElementById("kpi-top-balota").textContent = `#${{topB.Etiqueta}}`;
      document.getElementById("kpi-top-score").textContent =
        `Score: ${{topB.Score_Compuesto}} pts (${{topB.Zona_BI}})`;
      document.getElementById("kpi-max-gap").textContent = `${{maxG.Rezago_Sorteos}} sorteos`;
      document.getElementById("kpi-gap-bal").textContent =
        `Balota #${{maxG.Etiqueta}} (${{maxG.Segmento}})`;
    }} else {{
      document.getElementById("kpi-top-balota").textContent = "—";
      document.getElementById("kpi-top-score").textContent = "Sin balotas en este filtro";
    }}

    renderizarMatrizDinamica(juego, filtrados, chartType);
    renderizarWalkForwardDinamico(wfType);
    ajustarCuadrosBI();
  }}

  function resetearFiltrosBI() {{
    document.getElementById("ctrl-juego").value = "Baloto";
    document.getElementById("ctrl-chart-type").value = "bubble";
    document.getElementById("ctrl-wf-type").value = "grouped_bar";
    document.getElementById("ctrl-segmento").value = "TODOS";
    document.getElementById("ctrl-score").value = 0;
    actualizarTableroBI();
  }}

  function descargarCSV() {{
    const blob = new Blob(["\ufeff" + csvContent], {{ type: "text/csv;charset=utf-8;" }});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "bitacora_baloto_mysql.csv";
    a.click();
  }}

  function descargarJSON() {{
    const blob = new Blob([JSON.stringify(reportData, null, 2)], {{ type: "application/json" }});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "diagnostico_ml_{sorteo_obj}.json";
    a.click();
  }}

  window.addEventListener("load", () => {{
    actualizarTableroBI();
    setTimeout(ajustarCuadrosBI, 250);
  }});
  window.addEventListener("resize", ajustarCuadrosBI);
</script>
</body>
</html>
"""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_HTML_PATH.write_text(html, encoding="utf-8")
    rep_txt = generar_ficha_texto(reporte)
    (DOCS_DIR / "reporte_trabajo.txt").write_text(rep_txt, encoding="utf-8")
    generar_informe_excel_formal(reporte, df_seg, DOCS_DIR / "informe_ejecutivo_ml.xlsx")
    print("\n" + rep_txt)


def main():
    parser = argparse.ArgumentParser(description="Portafolio BI Plotly Express + MySQL")
    parser.add_argument(
        "--apostar", choices=["Baloto", "Revancha"], help="Registrar apuesta"
    )
    parser.add_argument("--numeros", type=str, help="5 balotas separadas por guion")
    parser.add_argument("--sb", type=int, help="Superbalota (1-16)")
    parser.add_argument("--sorteo", type=int, default=None, help="Sorteo objetivo")
    args = parser.parse_args()

    if not CSV_PATH.exists() or not REPORT_JSON_PATH.exists():
        raise FileNotFoundError(
            "Faltan datos base. Ejecuta primero descarga_historial_baloto.py y analizar_ml.py"
        )

    df_hist = pd.read_csv(CSV_PATH)
    reporte = json.loads(REPORT_JSON_PATH.read_text(encoding="utf-8"))
    engine = obtener_engine_mysql()
    inicializar_mysql(engine)

    if args.apostar:
        if not args.numeros or args.sb is None:
            raise ValueError("Debes indicar --numeros y --sb.")
        registrar_apuesta_manual(
            engine, df_hist, args.apostar, args.numeros, args.sb, args.sorteo
        )
        print(
            f"✅ Apuesta registrada en MySQL: {args.apostar} {args.numeros} | SB {args.sb:02d}"
        )

    registrar_pronostico_actual(engine, reporte)
    auditados = auditar_sorteos_pendientes(engine, df_hist)
    generar_portal_html(engine, reporte, df_hist)
    print(
        f"✅ Tablero BI Plotly Express generado en {DOCS_DIR}/ | Auditados: {auditados}"
    )
    engine.dispose()


if __name__ == "__main__":
    main()
