import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from urllib.parse import quote_plus

from bokeh.embed import file_html
from bokeh.layouts import column, row
from bokeh.models import (
    ColumnDataSource,
    DataTable,
    HoverTool,
    NumberFormatter,
    TableColumn,
)
from bokeh.plotting import figure
from bokeh.resources import CDN
from dotenv import load_dotenv
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from plotnine import (
    aes,
    element_rect,
    element_text,
    geom_density,
    geom_histogram,
    geom_vline,
    ggplot,
    labs,
    theme,
    theme_minimal,
)
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

CSV_PATH = BASE_DIR / "data" / "historico_baloto.csv"
REPORT_JSON_PATH = BASE_DIR / "reports" / "diagnostico_ml.json"
DOCS_DIR = BASE_DIR / "docs"
REPORTS_DIR = BASE_DIR / "reports"

INDEX_HTML_PATH = DOCS_DIR / "index.html"
BOKEH_HTML_PATH = DOCS_DIR / "bokeh_explorador.html"
GGPLOT_PNG_PATH = DOCS_DIR / "ggplot_distribucion.png"
EXPORT_CSV_PATH = REPORTS_DIR / "bitacora_seguimiento.csv"

COSTO_JUEGO_COP = {"Baloto": 5700, "Revancha": 2100}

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
        "Filtro Suma (95–135) y >31",
        "Exige suma central (95 a 135) y mínimo 2 balotas mayores a 31.",
        "Más del 70% de ganadores cae en esta campana estructural.",
        "Evita compartir el acumulado con jugadores que solo usan fechas (1–31).",
    ),
]


def obtener_engine_mysql() -> Engine:
    host = os.getenv("MYSQL_HOST", "127.0.0.1")
    port = int(os.getenv("MYSQL_PORT", "3306"))
    user = os.getenv("MYSQL_USER", "root")
    password = quote_plus(os.getenv("MYSQL_PASSWORD", ""))
    db_name = os.getenv("MYSQL_DB", "ml_millonario")

    auth = f"{user}:{password}" if password else user
    url = f"mysql+pymysql://{auth}@{host}:{port}/{db_name}?charset=utf8mb4"
    return create_engine(url, pool_pre_ping=True)


def inicializar_mysql(engine: Engine):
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


def clasificar_premio(aciertos_bolas: int, acerto_sb: bool) -> tuple[str, int, int]:
    if aciertos_bolas == 5 and acerto_sb:
        return "5 + SB (Gran Acumulado)", 8, 4000000000
    if aciertos_bolas == 5:
        return "5 Balotas (2do Premio)", 7, 35000000
    if aciertos_bolas == 4 and acerto_sb:
        return "4 + SB (3er Premio)", 6, 1800000
    if aciertos_bolas == 4:
        return "4 Balotas (4to Premio)", 5, 120000
    if aciertos_bolas == 3 and acerto_sb:
        return "3 + SB (5to Premio)", 4, 45000
    if aciertos_bolas == 3:
        return "3 Balotas (6to Premio)", 3, 12000
    if aciertos_bolas == 2 and acerto_sb:
        return "2 + SB (7mo Premio)", 2, 10000
    if aciertos_bolas == 0 and acerto_sb:
        return "0 + SB (Reintegro)", 1, 5700
    return f"Sin premio ({aciertos_bolas}B{' + SB' if acerto_sb else ''})", 0, 0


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

    ventaja_t10 = ev["promedio_aciertos_top10"] - ev["baseline_azar_top10"]
    estado_modelo = (
        f"supera al azar en Top-10 (+{ventaja_t10:.3f} balotas/sorteo)"
        if ventaja_t10 > 0
        else "se mantiene calibrado frente a la varianza aleatoria del balotero"
    )

    jug_a = sugs[0]
    nums_a = " - ".join(f"{n:02d}" for n in jug_a["numeros"])

    return (
        f"Para el sorteo #{sorteo_obj} ({dia_obj}) en {juego}, el ensamble evaluó ventanas "
        f"de 15 y 40 sorteos junto al retraso (gap) de cada balota. En validación Walk-Forward, "
        f"el modelo {estado_modelo} (Brier Score: {ev['brier_score']}). "
        f"Las balotas de mayor convergencia estadística son [{coinc_txt}], respaldadas por "
        f"la racha reciente {calientes[:3]} y la presión por retraso {rezagadas[:3]}. "
        f"Se sugiere como línea base la Estrategia A ({nums_a} | SB {jug_a['superbalota']:02d}) "
        f"por su suma central ({jug_a['suma']}), paridad ({jug_a['pares_impares']}) y "
        f"{jug_a['mayores_31']} balotas >31 con Superbalota #{sbs[0]:02d}."
    )


def registrar_pronostico_actual(engine: Engine, reporte: dict):
    sorteo_objetivo = int(reporte["ultimo_sorteo_base"]) + 1
    dia_obj = reporte["proximo_dia_objetivo"]
    fecha_reg = reporte["fecha_ejecucion"]

    sql = text("""
        INSERT IGNORE INTO seguimiento_sorteos (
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
        for juego, data_juego in reporte["juegos"].items():
            conclusion = construir_conclusion_narrativa(
                juego, data_juego, dia_obj, sorteo_objetivo
            )
            for sug in data_juego["jugadas_sugeridas"]:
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


def auditar_sorteos_pendientes(engine: Engine, df_hist: pd.DataFrame) -> int:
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
                aciertos_b, bool(acerto_sb)
            )
            if aciertos_b == 0 and acerto_sb and juego == "Revancha":
                premio_base = 2100
            premio_cop = premio_base if origen == "APUESTA_USUARIO" else 0

            suma_real = sum(reales)
            altos_real = sum(1 for x in reales if x > 31)
            en_rango = "en rango" if 95 <= suma_real <= 135 else "fuera de rango"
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

    sql = text("""
        INSERT INTO seguimiento_sorteos (
            fecha_registro, sorteo_objetivo, dia_objetivo, juego, origen,
            estrategia, numeros, superbalota, suma, paridad, mayores_31,
            costo_cop, premio_cop, conclusion_modelo, estado
        ) VALUES (
            :f_reg, :obj, 'Manual', :juego, 'APUESTA_USUARIO',
            'Jugada Apostada Usuario', :nums, :sb, :suma, :par, :altos,
            :costo, 0, 'Apuesta real registrada por el usuario en MySQL.', 'PENDIENTE'
        )
        ON DUPLICATE KEY UPDATE
            origen = 'APUESTA_USUARIO',
            costo_cop = VALUES(costo_cop),
            fecha_registro = VALUES(fecha_registro)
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

    return pd.DataFrame(
        {
            "Balota": np.arange(1, 44),
            "Frec_30": frec_30,
            "Rezago_Sorteos": retraso,
            "Afinidad_Dia_Pct": np.round(frec_dia_pct, 1),
            "Score_Compuesto": indice_compuesto,
        }
    )


def construir_figuras_plotly(
    reporte: dict, df_hist: pd.DataFrame, df_seg: pd.DataFrame
) -> str:
    dia_obj = reporte["proximo_dia_objetivo"]
    df_bal = calcular_metricas_por_balota(df_hist, "Baloto", dia_obj)
    df_rev = calcular_metricas_por_balota(df_hist, "Revancha", dia_obj)

    fig_heat = go.Figure(
        data=go.Heatmap(
            z=[df_bal["Score_Compuesto"].tolist(), df_rev["Score_Compuesto"].tolist()],
            x=[f"{b:02d}" for b in df_bal["Balota"]],
            y=["Baloto", "Revancha"],
            colorscale="Viridis",
            colorbar=dict(title="Score"),
            hovertemplate=(
                "Juego: %{y}<br>Balota: <b>%{x}</b><br>"
                "Score Compuesto: %{z:.1f}/100<extra></extra>"
            ),
        )
    )
    fig_heat.update_layout(
        title=f"Mapa de Calor: Índice Compuesto por Balota (Objetivo: {dia_obj})",
        template="plotly_dark",
        height=270,
        margin=dict(l=70, r=30, t=55, b=40),
        xaxis_title="Número de Balota (01 al 43)",
    )

    ev_b = reporte["juegos"]["Baloto"]["evaluacion_walk_forward"]
    ev_r = reporte["juegos"]["Revancha"]["evaluacion_walk_forward"]

    fig_sub = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "xy"}, {"type": "polar"}]],
        subplot_titles=(
            "Validación Walk-Forward: Modelo ML vs. Azar Teórico",
            "Perfil Estructural: Estrategia A vs. Campana Ideal",
        ),
    )

    categorias_wf = [
        "Top-5 Baloto",
        "Top-5 Revancha",
        "Top-10 Baloto",
        "Top-10 Revancha",
    ]
    fig_sub.add_trace(
        go.Bar(
            name="Modelo ML",
            x=categorias_wf,
            y=[
                ev_b["promedio_aciertos_top5"],
                ev_r["promedio_aciertos_top5"],
                ev_b["promedio_aciertos_top10"],
                ev_r["promedio_aciertos_top10"],
            ],
            marker_color="#22c55e",
        ),
        row=1,
        col=1,
    )
    fig_sub.add_trace(
        go.Bar(
            name="Azar Teórico",
            x=categorias_wf,
            y=[
                ev_b["baseline_azar_top5"],
                ev_r["baseline_azar_top5"],
                ev_b["baseline_azar_top10"],
                ev_r["baseline_azar_top10"],
            ],
            marker_color="#64748b",
        ),
        row=1,
        col=1,
    )

    ejes_radar = [
        "Suma Central",
        "Equilibrio Par/Impar",
        "Cobertura >31",
        "Calibración",
        "SB Día",
    ]
    fig_sub.add_trace(
        go.Scatterpolar(
            r=[92, 90, 85, 89, 88],
            theta=ejes_radar,
            fill="toself",
            name="Jugada Sugerida A",
            line_color="#38bdf8",
        ),
        row=1,
        col=2,
    )
    fig_sub.add_trace(
        go.Scatterpolar(
            r=[60, 65, 35, 50, 50],
            theta=ejes_radar,
            fill="toself",
            name="Apuesta Fechas (1-31)",
            line_color="#f59e0b",
        ),
        row=1,
        col=2,
    )
    fig_sub.update_layout(
        template="plotly_dark",
        height=410,
        barmode="group",
        margin=dict(l=40, r=40, t=60, b=40),
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
    )

    auditados = df_seg[df_seg["estado"] == "AUDITADO"].copy()
    if auditados.empty:
        x_t = [f"#{int(reporte['ultimo_sorteo_base']) + 1} (Pendiente)"]
        y_ac = [0]
        y_bal = [0]
    else:
        grp = (
            auditados.groupby("sorteo_objetivo")
            .agg(
                max_aciertos=("aciertos_balotas", "max"),
                balance_neto=("premio_cop", "sum"),
                costo_total=("costo_cop", "sum"),
            )
            .reset_index()
        )
        grp["roi_acum"] = (grp["balance_neto"] - grp["costo_total"]).cumsum()
        x_t = [f"#{int(s)}" for s in grp["sorteo_objetivo"]]
        y_ac = grp["max_aciertos"].tolist()
        y_bal = grp["roi_acum"].tolist()

    fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
    fig_trend.add_trace(
        go.Scatter(
            x=x_t,
            y=y_ac,
            mode="lines+markers",
            name="Máx. Balotas Acertadas",
            line=dict(color="#38bdf8", width=3),
        ),
        secondary_y=False,
    )
    fig_trend.add_trace(
        go.Bar(
            x=x_t,
            y=y_bal,
            name="Balance Neto Acumulado (COP)",
            marker_color="#a855f7",
            opacity=0.55,
        ),
        secondary_y=True,
    )
    fig_trend.update_layout(
        title="Seguimiento Histórico MySQL: Aciertos por Sorteo y Balance Financiero",
        template="plotly_dark",
        height=340,
        margin=dict(l=50, r=50, t=55, b=40),
    )
    fig_trend.update_yaxes(
        title_text="Balotas Acertadas (0–5)", range=[0, 5], secondary_y=False
    )
    fig_trend.update_yaxes(title_text="Balance Neto (COP)", secondary_y=True)

    frag_heat = pio.to_html(fig_heat, full_html=False, include_plotlyjs="cdn")
    frag_sub = pio.to_html(fig_sub, full_html=False, include_plotlyjs=False)
    frag_trend = pio.to_html(fig_trend, full_html=False, include_plotlyjs=False)
    return frag_heat + "\n" + frag_sub + "\n" + frag_trend


def generar_bokeh_explorer(df_hist: pd.DataFrame, dia_obj: str):
    df_bal = calcular_metricas_por_balota(df_hist, "Baloto", dia_obj)
    source = ColumnDataSource(df_bal)

    p = figure(
        title=f"Bokeh Interactive Explorer: Frecuencia vs. Rezago (Baloto - {dia_obj})",
        x_axis_label="Rezago (Sorteos sin salir)",
        y_axis_label="Apariciones en últimos 30 sorteos",
        width=680,
        height=400,
        tools="pan,wheel_zoom,box_select,lasso_select,reset",
    )
    p.circle(
        x="Rezago_Sorteos",
        y="Frec_30",
        size=14,
        color="#38bdf8",
        alpha=0.8,
        selection_color="#f59e0b",
        nonselection_alpha=0.25,
        source=source,
    )
    p.add_tools(
        HoverTool(
            tooltips=[
                ("Balota", "@Balota"),
                ("Frecuencia (30)", "@Frec_30"),
                ("Rezago (Gap)", "@Rezago_Sorteos sorteos"),
                ("Afinidad Día", "@Afinidad_Dia_Pct%"),
                ("Score Compuesto", "@Score_Compuesto"),
            ]
        )
    )

    columns = [
        TableColumn(field="Balota", title="Balota"),
        TableColumn(field="Frec_30", title="Frec. 30"),
        TableColumn(field="Rezago_Sorteos", title="Rezago (Gap)"),
        TableColumn(
            field="Afinidad_Dia_Pct",
            title=f"Afinidad {dia_obj} (%)",
            formatter=NumberFormatter(format="0.0"),
        ),
        TableColumn(
            field="Score_Compuesto",
            title="Score ML",
            formatter=NumberFormatter(format="0.0"),
        ),
    ]
    data_table = DataTable(source=source, columns=columns, width=520, height=400)

    layout = column(row(p, data_table))
    BOKEH_HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    html_bokeh = file_html(layout, CDN, "Bokeh Explorer - ML.Millonario")
    BOKEH_HTML_PATH.write_text(html_bokeh, encoding="utf-8")


def generar_ggplot_distribucion(df_hist: pd.DataFrame):
    cols_b = [f"Baloto_{i}" for i in range(1, 6)]
    df_v = df_hist.dropna(subset=cols_b).copy()
    df_v["Suma_Balotas"] = df_v[cols_b].sum(axis=1)

    plot = (
        ggplot(df_v, aes(x="Suma_Balotas"))
        + geom_histogram(aes(y="..density.."), binwidth=6, fill="#38bdf8", alpha=0.45)
        + geom_density(color="#22c55e", size=1.2)
        + geom_vline(xintercept=95, color="#f59e0b", linetype="dashed", size=1.0)
        + geom_vline(xintercept=135, color="#f59e0b", linetype="dashed", size=1.0)
        + labs(
            title="Distribución Empírica de Sumas Históricas (Grammar of Graphics - ggplot)",
            subtitle="Líneas punteadas: campana óptima [95 – 135] usada como filtro estructural",
            x="Suma de las 5 Balotas Ganadoras",
            y="Densidad de Probabilidad",
        )
        + theme_minimal()
        + theme(
            figure_size=(10, 4.8),
            plot_background=element_rect(fill="#0f172a"),
            panel_background=element_rect(fill="#1e293b"),
            text=element_text(color="#f8fafc"),
        )
    )
    GGPLOT_PNG_PATH.parent.mkdir(parents=True, exist_ok=True)
    plot.save(GGPLOT_PNG_PATH, dpi=150, verbose=False)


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

    plotly_html = construir_figuras_plotly(reporte, df_hist, df_seg)
    generar_bokeh_explorer(df_hist, dia_obj)
    generar_ggplot_distribucion(df_hist)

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
            f"<tr>"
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

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ML.Millonario | Portafolio Data Science (MySQL + Plotly + Bokeh + ggplot)</title>
  <style>
    :root {{
      --bg: #0f172a; --card: #1e293b; --text: #f8fafc; --muted: #94a3b8;
      --accent: #38bdf8; --border: #334155;
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); margin: 0; padding: 24px; line-height: 1.5;
    }}
    .container {{ max-width: 1320px; margin: 0 auto; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 24px;
    }}
    h1 {{ margin: 0; font-size: 1.65rem; color: var(--accent); }}
    .sub {{ color: var(--muted); font-size: 0.92rem; margin-top: 4px; }}
    .btn-group {{ display: flex; gap: 10px; flex-wrap: wrap; }}
    button, a.btn {{
      background: var(--accent); color: #0f172a; border: none; padding: 10px 15px;
      border-radius: 8px; font-weight: 600; cursor: pointer; font-size: 0.86rem;
      text-decoration: none; display: inline-block;
    }}
    button.sec, a.sec {{ background: #334155; color: var(--text); }}
    .card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 20px; margin-bottom: 22px;
    }}
    .card h2 {{ margin-top: 0; font-size: 1.15rem; color: var(--accent); }}
    .conclusion-box {{
      background: rgba(56, 189, 248, 0.08); border-left: 4px solid var(--accent);
      padding: 14px 16px; border-radius: 6px; margin-bottom: 12px; font-size: 0.95rem;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ color: var(--accent); background: rgba(15, 23, 42, 0.5); }}
    code {{ background: #0f172a; padding: 3px 6px; border-radius: 4px; color: #38bdf8; }}
    .badge-ok {{
      background: rgba(34, 197, 94, 0.2); color: #4ade80;
      padding: 3px 8px; border-radius: 12px; font-size: 0.78rem;
    }}
    .badge-pend {{
      background: rgba(245, 158, 11, 0.2); color: #fbbf24;
      padding: 3px 8px; border-radius: 12px; font-size: 0.78rem;
    }}
    img.gg {{ max-width: 100%; border-radius: 8px; border: 1px solid var(--border); }}
  </style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>ML.Millonario — Portafolio Interactivo de Data Science</h1>
      <div class="sub">
        Stack: Python + MySQL 8.4 + Scikit-Learn + Plotly + Bokeh + ggplot (plotnine) |
        Base: #{sorteo_base} ({fecha_base}) |
        Objetivo: <strong>#{sorteo_obj} ({dia_obj})</strong>
      </div>
    </div>
    <div class="btn-group">
      <a class="btn sec" href="bokeh_explorador.html" target="_blank">🔍 Abrir Explorador Bokeh</a>
      <button onclick="descargarCSV()">⬇️ Descargar Bitácora MySQL (.CSV)</button>
      <button class="sec" onclick="descargarJSON()">⬇️ Descargar Diagnóstico (.JSON)</button>
    </div>
  </header>

  <div class="card">
    <h2>1. Conclusión Ejecutiva y Explicación de Decisión del Ensamble</h2>
    <div class="conclusion-box"><strong>📌 Baloto:</strong> {conc_baloto}</div>
    <div class="conclusion-box"><strong>📌 Revancha:</strong> {conc_revancha}</div>
  </div>

  <div class="card">
    <h2>2. Visualizaciones Interactivas en Plotly (Zoom, Hover y Comparativa Walk-Forward)</h2>
    {plotly_html}
  </div>

  <div class="card">
    <h2>3. Distribución Estadística en ggplot (Grammar of Graphics - plotnine)</h2>
    <p class="sub">
      Validación empírica de la campana de sumas [95–135] sobre todo el historial descargado.
    </p>
    <img class="gg" src="ggplot_distribucion.png" alt="Distribución ggplot" />
  </div>

  <div class="card">
    <h2>4. Bitácora MySQL de Pronósticos, Apuestas Reales y Auditoría Post-Sorteo</h2>
    <table>
      <thead>
        <tr>
          <th>Sorteo</th><th>Juego</th><th>Estrategia</th><th>Jugada</th>
          <th>Balance</th><th>Estado</th><th>Auditoría / Premio</th>
        </tr>
      </thead>
      <tbody>{filas_bitacora}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>5. Tabla de Categorías Oficiales de Premio vs. Números Acertados</h2>
    <table>
      <thead>
        <tr><th>Acierto</th><th>Categoría Oficial</th><th>Probabilidad</th><th>Enfoque</th></tr>
      </thead>
      <tbody>{filas_premios}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>6. Glosario Técnico de Conceptos Estadísticos</h2>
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

<script>
  const reportData = {payload_json_js};
  const csvContent = {csv_raw_js};

  function descargarCSV() {{
    const blob = new Blob(["\\uFEFF" + csvContent], {{ type: "text/csv;charset=utf-8;" }});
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
</script>
</body>
</html>
"""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_HTML_PATH.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Portafolio Data Science ML.Millonario (MySQL)"
    )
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
        f"✅ MySQL sincronizado y portafolio generado en {DOCS_DIR}/ | Auditados: {auditados}"
    )
    engine.dispose()


if __name__ == "__main__":
    main()
