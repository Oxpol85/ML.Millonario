from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import unicodedata
from urllib.parse import quote_plus

import numpy as np
import pandas as pd

try:
    import openpyxl  # noqa: F401
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.table import Table, TableStyleInfo
except ImportError as exc:
    raise SystemExit(
        "Falta openpyxl en este entorno. Instálalo con: pip install openpyxl"
    ) from exc

try:
    from sqlalchemy import create_engine, inspect, text
except ImportError as exc:
    raise SystemExit(
        "Falta sqlalchemy en este entorno. Instálalo con: pip install sqlalchemy pymysql"
    ) from exc


BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
OUT_XLSX = OUT_DIR / "ml_millonario_modelo_bi.xlsx"
OUT_SUMMARY = OUT_DIR / "resumen_esquema_bi.json"

CTRL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")
NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9_]+")
NUM_RE = re.compile(r"\d+")

EXCLUIR_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".vscode"}
MESES_ES = [
    "", "Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio",
    "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre",
]
DIAS_ES = [
    "", "Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo",
]


def cargar_env(env_path: Path) -> dict[str, str]:
    cfg: dict[str, str] = {}
    if not env_path.exists():
        return cfg
    for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        k, v = line.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
            v = v[1:-1]
        cfg[k.strip()] = v
    return cfg


def conectar_mysql(cfg: dict[str, str]):
    driver = None
    for mod, drv in [
        ("pymysql", "mysql+pymysql"),
        ("mysql.connector", "mysql+mysqlconnector"),
        ("MySQLdb", "mysql+mysqldb"),
    ]:
        try:
            __import__(mod)
            driver = drv
            break
        except ImportError:
            continue
    if not driver:
        raise SystemExit(
            "Falta un driver MySQL (pymysql, mysql-connector-python o mysqlclient)."
        )

    host = cfg.get("MYSQL_HOST", "127.0.0.1")
    port = cfg.get("MYSQL_PORT", "3306")
    user = cfg.get("MYSQL_USER", "")
    pwd = quote_plus(cfg.get("MYSQL_PASSWORD", ""))
    db = cfg.get("MYSQL_DB", "")
    url = f"{driver}://{quote_plus(user)}:{pwd}@{host}:{port}/{db}"
    return create_engine(url, connect_args={"connect_timeout": 5})


def sha256_archivo(path: Path, max_mb: int = 25) -> str:
    try:
        if path.stat().st_size > max_mb * 1024 * 1024:
            return "OMITIDO_MAYOR_25MB"
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError as e:
        return f"ERROR: {e}"


def ruta_rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(BASE_DIR.resolve()))
    except ValueError:
        return str(path)


def resolver_ruta(valor) -> Path | None:
    if valor is None:
        return None
    s = str(valor).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return None
    p = Path(s).expanduser()
    if p.is_absolute():
        return p
    return BASE_DIR / p


def ascii_slug(texto: str) -> str:
    norm = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode("ascii")
    slug = NON_ALNUM_RE.sub("_", norm).strip("_")
    return slug or "hoja"


def nombre_hoja_unico(nombre: str, usados_lower: set[str]) -> str:
    base = ascii_slug(nombre)[:31]
    cand = base
    i = 2
    while cand.lower() in usados_lower:
        suf = f"_{i}"
        cand = base[: 31 - len(suf)] + suf
        i += 1
    usados_lower.add(cand.lower())
    return cand


def nombre_tabla_unico(hoja: str, usados_lower: set[str]) -> str:
    base = ("tbl_" + ascii_slug(hoja))[:200]
    cand = base
    i = 2
    while cand.lower() in usados_lower:
        suf = f"_{i}"
        cand = base[: 200 - len(suf)] + suf
        i += 1
    usados_lower.add(cand.lower())
    return cand


def limpiar_columnas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    vistos: set[str] = set()
    nuevos: list[str] = []
    for idx, col in enumerate(df.columns, start=1):
        c = CTRL_RE.sub("", str(col)).replace("\n", " ").replace("\r", " ").replace("\t", " ").strip()
        if not c:
            c = f"col_{idx}"
        cand = c
        k = 2
        while cand.lower() in vistos:
            cand = f"{c}_{k}"
            k += 1
        vistos.add(cand.lower())
        nuevos.append(cand)
    df.columns = nuevos
    return df


def _limpiar_celda(x, hoja: str, col: str, row_idx: int, truncs: list[dict]):
    if x is None:
        return None
    if isinstance(x, (dict, list, tuple, set)):
        s = json.dumps(x, ensure_ascii=False, default=str)
        s = CTRL_RE.sub("", s)
        if len(s) > 32700:
            truncs.append({"hoja": hoja, "columna": col, "fila": row_idx, "longitud_original": len(s)})
            return s[:32700] + "...[TRUNC]"
        return s
    if isinstance(x, (bytes, bytearray)):
        return CTRL_RE.sub("", x.decode("utf-8", errors="replace"))[:32700]
    if isinstance(x, np.ndarray):
        return json.dumps(x.tolist(), ensure_ascii=False, default=str)[:32700]
    if isinstance(x, bool):
        return x
    if isinstance(x, Decimal):
        return float(x)
    if isinstance(x, (datetime, pd.Timestamp)):
        if pd.isna(x):
            return None
        return x.replace(tzinfo=None)
    if isinstance(x, date):
        return x
    try:
        if pd.isna(x):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, str):
        s = CTRL_RE.sub("", x)
        if len(s) > 32700:
            truncs.append({"hoja": hoja, "columna": col, "fila": row_idx, "longitud_original": len(s)})
            return s[:32700] + "...[TRUNC]"
        return s
    return x


def limpiar_df_para_excel(df: pd.DataFrame, hoja: str, truncs: list[dict]) -> pd.DataFrame:
    df = limpiar_columnas(df)
    for col in df.columns:
        serie = df[col]
        if isinstance(serie.dtype, pd.DatetimeTZDtype):
            df[col] = serie.dt.tz_localize(None)
        elif pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie):
            df[col] = serie.replace([np.inf, -np.inf], np.nan)
        elif serie.dtype == object or pd.api.types.is_string_dtype(serie):
            df[col] = [
                _limpiar_celda(val, hoja, col, idx + 2, truncs)
                for idx, val in enumerate(serie.tolist())
            ]
    return df


def leer_csv_seguro(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1"):
        for sep in (None, ",", ";", "\t"):
            try:
                kwargs = {"encoding": enc, "sep": sep}
                if sep is None:
                    kwargs["engine"] = "python"
                df = pd.read_csv(path, **kwargs)
                if df.shape[1] >= 1:
                    return df
            except UnicodeDecodeError:
                break
            except Exception:
                continue
    raise RuntimeError(f"No se pudo leer CSV: {path}")


def es_primo(n: int) -> int:
    if n < 2:
        return 0
    for i in range(2, int(math.isqrt(n)) + 1):
        if n % i == 0:
            return 0
    return 1


def parsear_bolas(val) -> list[int]:
    if val is None:
        return []
    try:
        if pd.isna(val):
            return []
    except (TypeError, ValueError):
        pass
    return [int(x) for x in NUM_RE.findall(str(val))]


def es_tabla_dict_homogenea(d: dict) -> bool:
    if len(d) < 2:
        return False
    if not all(isinstance(v, dict) and len(v) > 0 for v in d.values()):
        return False
    conjuntos = [set(v.keys()) for v in d.values()]
    return len(set.intersection(*conjuntos)) >= 1


def recolectar_json(
    data,
    origen: str,
    kv_rows: list[dict],
    list_val_rows: list[dict],
    tablas_extra: list[tuple[str, str, pd.DataFrame]],
    max_kv: int = 200_000,
    max_tablas: int = 18,
):
    contador_tablas = [0]

    def add_kv(ruta: str, val):
        if len(kv_rows) >= max_kv:
            return
        if val is None:
            kv_rows.append({
                "archivo_origen": origen, "ruta_clave": ruta,
                "tipo_dato": "null", "valor_num": np.nan, "valor_bool": None, "valor_texto": None,
            })
        elif isinstance(val, bool):
            kv_rows.append({
                "archivo_origen": origen, "ruta_clave": ruta,
                "tipo_dato": "bool", "valor_num": np.nan, "valor_bool": val, "valor_texto": str(val),
            })
        elif isinstance(val, (int, float)):
            vnum = float(val) if not (isinstance(val, float) and (math.isnan(val) or math.isinf(val))) else np.nan
            kv_rows.append({
                "archivo_origen": origen, "ruta_clave": ruta,
                "tipo_dato": type(val).__name__, "valor_num": vnum, "valor_bool": None, "valor_texto": str(val),
            })
        else:
            s = str(val)
            kv_rows.append({
                "archivo_origen": origen, "ruta_clave": ruta,
                "tipo_dato": "str", "valor_num": np.nan, "valor_bool": None, "valor_texto": s[:32700],
            })

    def caminar(obj, ruta: str, es_raiz: bool = False):
        if isinstance(obj, dict):
            if es_tabla_dict_homogenea(obj) and contador_tablas[0] < max_tablas:
                filas = []
                for k, v in obj.items():
                    plano = pd.json_normalize(v, sep="_").to_dict(orient="records")[0]
                    fila = {"archivo_origen": origen, "clave_seccion": str(k)}
                    fila.update(plano)
                    filas.append(fila)
                suf = f"_{ascii_slug(ruta)}" if ruta else ""
                tablas_extra.append((
                    f"j_{ascii_slug(Path(origen).stem)[:14]}{suf}",
                    f"JSON tabla dict: {origen} -> {ruta or 'raiz'}",
                    pd.DataFrame(filas),
                ))
                contador_tablas[0] += 1
            for k, v in obj.items():
                nueva_ruta = f"{ruta}.{k}" if ruta else str(k)
                caminar(v, nueva_ruta, False)
        elif isinstance(obj, list):
            if not obj:
                add_kv(ruta, "[]")
                return
            if all(isinstance(el, dict) for el in obj):
                if (es_raiz or len(obj) >= 2) and contador_tablas[0] < max_tablas:
                    df_list = pd.json_normalize(obj, sep="_")
                    df_list.insert(0, "registro_idx", range(1, len(df_list) + 1))
                    df_list.insert(0, "archivo_origen", origen)
                    suf = f"_{ascii_slug(ruta)}" if ruta else ""
                    tablas_extra.append((
                        f"j_{ascii_slug(Path(origen).stem)[:14]}{suf}",
                        f"JSON lista: {origen} -> {ruta or 'raiz'}",
                        df_list,
                    ))
                    contador_tablas[0] += 1
                for idx, el in enumerate(obj):
                    caminar(el, f"{ruta}[{idx}]", False)
            elif all(not isinstance(el, (dict, list)) for el in obj):
                for idx, el in enumerate(obj):
                    if len(list_val_rows) < max_kv:
                        list_val_rows.append({
                            "archivo_origen": origen,
                            "ruta_clave": ruta,
                            "idx": idx + 1,
                            "valor_num": float(el) if isinstance(el, (int, float)) and not isinstance(el, bool) else np.nan,
                            "valor_texto": None if el is None else str(el),
                        })
                add_kv(ruta, json.dumps(obj, ensure_ascii=False, default=str))
            else:
                for idx, el in enumerate(obj):
                    caminar(el, f"{ruta}[{idx}]", False)
        else:
            add_kv(ruta or "raiz", obj)

    caminar(data, "", True)


def main() -> None:
    inicio = datetime.now()
    alertas: list[str] = []
    truncamientos: list[dict] = []
    hojas_a_escribir: list[tuple[str, str, pd.DataFrame]] = []  # (nombre_sugerido, descripcion_origen, df)

    cfg = cargar_env(BASE_DIR / ".env")
    version_mysql = "DESCONOCIDA"
    tablas_mysql: dict[str, pd.DataFrame] = {}

    # 1) MYSQL: todas las tablas y vistas
    engine = conectar_mysql(cfg)
    insp = inspect(engine)
    with engine.connect() as conn:
        version_mysql = str(conn.execute(text("SELECT VERSION()")).scalar())
        nombres_tablas = sorted(insp.get_table_names())
        nombres_vistas = sorted(insp.get_view_names())
        for t in nombres_tablas:
            df_t = pd.read_sql(text(f"SELECT * FROM `{t}`"), conn)
            tablas_mysql[t] = df_t
            hojas_a_escribir.append((t, f"MySQL tabla: {cfg.get('MYSQL_DB','')}.{t}", df_t))
        for v in nombres_vistas:
            df_v = pd.read_sql(text(f"SELECT * FROM `{v}`"), conn)
            tablas_mysql[f"view_{v}"] = df_v
            hojas_a_escribir.append((f"v_{v}", f"MySQL vista: {cfg.get('MYSQL_DB','')}.{v}", df_v))
    engine.dispose()

    # 2) INVENTARIO DE ARCHIVOS DEL REPOSITORIO
    extensiones = {".csv", ".xlsx", ".json", ".html", ".pdf"}
    procesados_set: set[Path] = set()
    archivos_repo: list[Path] = []
    for root, dirs, files in os.walk(BASE_DIR):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUIR_DIRS)
        for fname in sorted(files):
            p = Path(root) / fname
            if p.resolve() in {OUT_XLSX.resolve(), OUT_SUMMARY.resolve()}:
                continue
            if p.suffix.lower() in extensiones:
                archivos_repo.append(p)

    # 3) CSV LOCALES (principales y comparativa contra MySQL)
    csv_principales = [
        (BASE_DIR / "data/historico_baloto.csv", "historico_baloto"),
        (BASE_DIR / "reports/bitacora_seguimiento.csv", "bitacora_seguimiento"),
        (BASE_DIR / "docs/archivo/catalogo_predicciones.csv", "catalogo_predicciones"),
    ]
    df_historico = pd.DataFrame()
    dfs_comparar_csv: list[tuple[str, pd.DataFrame]] = []

    for p_csv, nombre in csv_principales:
        if p_csv.exists():
            try:
                df_c = leer_csv_seguro(p_csv)
                procesados_set.add(p_csv.resolve())
                hojas_a_escribir.append((nombre, f"CSV local: {ruta_rel(p_csv)}", df_c))
                if nombre == "historico_baloto":
                    df_historico = df_c
                elif nombre == "bitacora_seguimiento":
                    dfs_comparar_csv.append((ruta_rel(p_csv), df_c))
            except Exception as e:
                alertas.append(f"Error leyendo {ruta_rel(p_csv)}: {e}")

    # Cualquier otro CSV en reports/backup_* o subcarpetas no cubierto aún
    for p in archivos_repo:
        if p.suffix.lower() == ".csv" and p.resolve() not in procesados_set:
            if p.name.startswith("backup_seguimiento_sorteos"):
                try:
                    df_bk = leer_csv_seguro(p)
                    dfs_comparar_csv.append((ruta_rel(p), df_bk))
                    procesados_set.add(p.resolve())
                except Exception as e:
                    alertas.append(f"Error leyendo respaldo {ruta_rel(p)}: {e}")
            else:
                try:
                    df_otro = leer_csv_seguro(p)
                    hojas_a_escribir.append((f"csv_{p.stem[:24]}", f"CSV adicional: {ruta_rel(p)}", df_otro))
                    procesados_set.add(p.resolve())
                except Exception as e:
                    alertas.append(f"Error leyendo CSV adicional {ruta_rel(p)}: {e}")

    # 3b) AUDITORIA DIFERENCIAS CSV/BACKUP vs MySQL seguimiento_sorteos
    filas_dif: list[dict] = []
    df_seg = tablas_mysql.get("seguimiento_sorteos", pd.DataFrame())
    llave_cols = ["sorteo_objetivo", "juego", "estrategia", "numeros"]
    if not df_seg.empty and all(c in df_seg.columns for c in llave_cols):
        set_mysql = {
            tuple(str(r[c]).strip() if pd.notna(r[c]) else "" for c in llave_cols)
            for _, r in df_seg.iterrows()
        }
        for origen_csv, df_cmp in dfs_comparar_csv:
            if all(c in df_cmp.columns for c in llave_cols):
                solo_csv = 0
                for idx, r in df_cmp.iterrows():
                    k = tuple(str(r[c]).strip() if pd.notna(r[c]) else "" for c in llave_cols)
                    if k not in set_mysql:
                        solo_csv += 1
                        d = {"archivo_origen": origen_csv, "fila_csv": idx + 2, "motivo": "NO_ESTA_EN_MYSQL"}
                        for col_k, val_k in zip(llave_cols, k):
                            d[col_k] = val_k
                        filas_dif.append(d)
                if solo_csv == 0:
                    filas_dif.append({
                        "archivo_origen": origen_csv, "fila_csv": None,
                        "motivo": "SIN_DIFERENCIAS_CONTRA_MYSQL",
                        "sorteo_objetivo": None, "juego": None, "estrategia": None, "numeros": None,
                    })
            else:
                faltan = [c for c in llave_cols if c not in df_cmp.columns]
                filas_dif.append({
                    "archivo_origen": origen_csv, "fila_csv": None,
                    "motivo": f"COLUMNAS_LLAVE_DISTINTAS_FALTAN: {faltan}",
                    "sorteo_objetivo": None, "juego": None, "estrategia": None, "numeros": None,
                })
    if filas_dif:
        hojas_a_escribir.append(("auditoria_dif_csv_mysql", "Comparativa CSV/backups vs MySQL seguimiento_sorteos", pd.DataFrame(filas_dif)))

    # 3c) CSVs ENLAZADOS DESDE archivo_informes.ruta_csv_jugadas
    df_arch = tablas_mysql.get("archivo_informes", pd.DataFrame())
    jugadas_enlazadas: list[pd.DataFrame] = []
    jsons_enlazados: list[tuple[Path, str]] = []
    if not df_arch.empty:
        for _, row in df_arch.iterrows():
            p_jcsv = resolver_ruta(row.get("ruta_csv_jugadas"))
            if p_jcsv and p_jcsv.exists() and p_jcsv.resolve() not in procesados_set:
                try:
                    df_jc = leer_csv_seguro(p_jcsv)
                    df_jc.insert(0, "modo_informe", row.get("modo"))
                    df_jc.insert(0, "sorteo_objetivo_ref", row.get("sorteo_objetivo"))
                    df_jc.insert(0, "archivo_origen", ruta_rel(p_jcsv))
                    jugadas_enlazadas.append(df_jc)
                    procesados_set.add(p_jcsv.resolve())
                except Exception as e:
                    alertas.append(f"Error leyendo ruta_csv_jugadas {p_jcsv}: {e}")
            p_jjson = resolver_ruta(row.get("ruta_json"))
            if p_jjson and p_jjson.exists() and p_jjson.resolve() not in procesados_set:
                jsons_enlazados.append((p_jjson, ruta_rel(p_jjson)))

    if jugadas_enlazadas:
        df_jug_cand = pd.concat(jugadas_enlazadas, ignore_index=True, sort=False)
        hojas_a_escribir.append(("fact_jugadas_candidatas", "CSVs enlazados desde archivo_informes.ruta_csv_jugadas", df_jug_cand))

    # 4) JSONs DE ML / AUDITORÍA / INFORMES (excluye .vscode/settings.json)
    kv_rows: list[dict] = []
    list_val_rows: list[dict] = []
    tablas_json: list[tuple[str, str, pd.DataFrame]] = []

    todos_jsons: list[tuple[Path, str]] = []
    for p in archivos_repo:
        if p.suffix.lower() == ".json":
            todos_jsons.append((p, ruta_rel(p)))
    vistos_json = {p.resolve() for p, _ in todos_jsons}
    for p_j, label in jsons_enlazados:
        if p_j.resolve() not in vistos_json:
            todos_jsons.append((p_j, label))
            vistos_json.add(p_j.resolve())

    for p_j, label in todos_jsons:
        try:
            data = json.loads(p_j.read_text(encoding="utf-8", errors="replace"))
            recolectar_json(data, label, kv_rows, list_val_rows, tablas_json)
            procesados_set.add(p_j.resolve())
        except Exception as e:
            alertas.append(f"Error leyendo JSON {label}: {e}")

    for nombre_j, desc_j, df_j in tablas_json:
        hojas_a_escribir.append((nombre_j, desc_j, df_j))
    if kv_rows:
        hojas_a_escribir.append(("json_kv_completo", "Todas las claves escalares de todos los JSON", pd.DataFrame(kv_rows)))
    if list_val_rows:
        hojas_a_escribir.append(("json_listas_valores", "Listas de valores simples extraídas de JSON", pd.DataFrame(list_val_rows)))

    # 5) HECHOS NORMALIZADOS (BOLA POR BOLA)
    max_balota_obs = 43
    max_sb_obs = 16

    # 5a) fact_bolas_pred + fact_sorteo_real_seg + fact_bolas_reales_seg desde seguimiento_sorteos
    if not df_seg.empty:
        bolas_pred_rows = []
        reales_unicos: dict[tuple, dict] = {}
        for _, r in df_seg.iterrows():
            bolas_p = parsear_bolas(r.get("numeros"))
            bolas_r = parsear_bolas(r.get("resultado_real"))
            set_r = set(bolas_r) if bolas_r else set()
            sb_val = r.get("superbalota")
            if pd.notna(sb_val):
                nums_sb = parsear_bolas(sb_val)
                if nums_sb:
                    max_sb_obs = max(max_sb_obs, max(nums_sb))
            sb_real_val = r.get("sb_real")
            if pd.notna(sb_real_val):
                nums_sbr = parsear_bolas(sb_real_val)
                if nums_sbr:
                    max_sb_obs = max(max_sb_obs, max(nums_sbr))

            for pos, b in enumerate(bolas_p, start=1):
                max_balota_obs = max(max_balota_obs, b)
                bolas_pred_rows.append({
                    "id_seguimiento": r.get("id"),
                    "sorteo_objetivo": r.get("sorteo_objetivo"),
                    "fecha_registro": r.get("fecha_registro"),
                    "juego": r.get("juego"),
                    "origen": r.get("origen"),
                    "estrategia": r.get("estrategia"),
                    "estado": r.get("estado"),
                    "posicion": pos,
                    "balota": b,
                    "acerto_en_real": (1 if b in set_r else 0) if set_r else None,
                    "decena": (b // 10) * 10,
                    "es_par": 1 if b % 2 == 0 else 0,
                    "es_primo": es_primo(b),
                    "mayor_31": 1 if b > 31 else 0,
                })
            if bolas_r:
                clave_r = (r.get("sorteo_objetivo"), str(r.get("juego", "")).strip())
                if clave_r not in reales_unicos:
                    reales_unicos[clave_r] = {
                        "sorteo_objetivo": r.get("sorteo_objetivo"),
                        "fecha_sorteo_real": r.get("fecha_sorteo_real"),
                        "juego": r.get("juego"),
                        "resultado_real": r.get("resultado_real"),
                        "sb_real": r.get("sb_real"),
                        "bolas": bolas_r,
                    }
                max_balota_obs = max(max_balota_obs, max(bolas_r))

        if bolas_pred_rows:
            hojas_a_escribir.append(("fact_bolas_pred", "Desglose bola por bola de seguimiento_sorteos.numeros", pd.DataFrame(bolas_pred_rows)))

        if reales_unicos:
            df_reales_cab = pd.DataFrame([
                {k: v for k, v in rec.items() if k != "bolas"}
                for rec in reales_unicos.values()
            ])
            hojas_a_escribir.append(("fact_sorteo_real_seg", "Resultados reales únicos por sorteo/juego (desde MySQL)", df_reales_cab))
            bolas_real_rows = []
            for rec in reales_unicos.values():
                for pos, b in enumerate(rec["bolas"], start=1):
                    bolas_real_rows.append({
                        "sorteo_objetivo": rec["sorteo_objetivo"],
                        "fecha_sorteo_real": rec["fecha_sorteo_real"],
                        "juego": rec["juego"],
                        "posicion": pos,
                        "balota": b,
                        "sb_real": rec["sb_real"],
                        "decena": (b // 10) * 10,
                        "es_par": 1 if b % 2 == 0 else 0,
                        "es_primo": es_primo(b),
                        "mayor_31": 1 if b > 31 else 0,
                    })
            hojas_a_escribir.append(("fact_bolas_reales_seg", "Desglose bola por bola de resultados reales únicos (MySQL)", pd.DataFrame(bolas_real_rows)))

    # 5b) fact_bolas_maestras desde archivo_informes
    if not df_arch.empty and "jugada_maestra" in df_arch.columns:
        bm_rows = []
        for _, r in df_arch.iterrows():
            bolas_m = parsear_bolas(r.get("jugada_maestra"))
            sb_m = r.get("superbalota")
            if pd.notna(sb_m):
                nums_sbm = parsear_bolas(sb_m)
                if nums_sbm:
                    max_sb_obs = max(max_sb_obs, max(nums_sbm))
            for pos, b in enumerate(bolas_m, start=1):
                max_balota_obs = max(max_balota_obs, b)
                bm_rows.append({
                    "sorteo_objetivo": r.get("sorteo_objetivo"),
                    "modo": r.get("modo"),
                    "fecha_sorteo": r.get("fecha_sorteo"),
                    "semana_iso": r.get("semana_iso"),
                    "sorteo_base": r.get("sorteo_base"),
                    "posicion": pos,
                    "balota": b,
                    "superbalota": sb_m,
                    "decena": (b // 10) * 10,
                    "es_par": 1 if b % 2 == 0 else 0,
                    "es_primo": es_primo(b),
                    "mayor_31": 1 if b > 31 else 0,
                })
        if bm_rows:
            hojas_a_escribir.append(("fact_bolas_maestras", "Desglose bola por bola de archivo_informes.jugada_maestra", pd.DataFrame(bm_rows)))

    # 6) DIMENSIONES PARA MODELO ESTRELLA
    dim_balotas = pd.DataFrame([
        {
            "balota": n,
            "balota_2d": f"{n:02d}",
            "decena": (n // 10) * 10,
            "rango_decena": f"{(n // 10) * 10:02d}-{(n // 10) * 10 + 9:02d}",
            "es_par": 1 if n % 2 == 0 else 0,
            "paridad": "Par" if n % 2 == 0 else "Impar",
            "es_primo": es_primo(n),
            "mayor_31": 1 if n > 31 else 0,
            "grupo_alto_bajo": "Alto (>31)" if n > 31 else "Bajo (<=31)",
            "ultimo_digito": n % 10,
            "cuadrante": 1 if n <= 11 else (2 if n <= 22 else (3 if n <= 33 else 4)),
        }
        for n in range(1, max_balota_obs + 1)
    ])
    hojas_a_escribir.append(("dim_balotas", f"Dimensión números 1..{max_balota_obs}", dim_balotas))

    dim_sb = pd.DataFrame([
        {
            "superbalota": n,
            "sb_2d": f"{n:02d}",
            "es_par": 1 if n % 2 == 0 else 0,
            "paridad": "Par" if n % 2 == 0 else "Impar",
            "es_primo": es_primo(n),
            "rango_sb": "01-08" if n <= 8 else "09-16+",
        }
        for n in range(1, max_sb_obs + 1)
    ])
    hojas_a_escribir.append(("dim_superbalotas", f"Dimensión superbalota 1..{max_sb_obs}", dim_sb))

    if not df_seg.empty and all(c in df_seg.columns for c in ["juego", "origen", "estrategia"]):
        dim_est = (
            df_seg.groupby(["juego", "origen", "estrategia"], dropna=False)
            .size()
            .reset_index(name="total_registros")
        )
        dim_est.insert(0, "estrategia_id", range(1, len(dim_est) + 1))
        hojas_a_escribir.append(("dim_estrategias", "Catálogo único juego/origen/estrategia", dim_est))

    # Calendario dinámico a partir de todas las columnas con 'fecha'
    fechas_obs: set[date] = set()
    for df_src in [df_arch, df_seg, df_historico]:
        if df_src.empty:
            continue
        for col in df_src.columns:
            if "fecha" in str(col).lower():
                parsed = pd.to_datetime(df_src[col], errors="coerce").dropna()
                for ts in parsed:
                    if 1995 <= ts.year <= 2035:
                        fechas_obs.add(ts.date())
    if fechas_obs:
        min_d, max_d = min(fechas_obs), max(fechas_obs)
        if (max_d - min_d).days > 15000:
            alertas.append(f"Rango de fechas extremo ({min_d}..{max_d}); acotado a 2000-01-01..2030-12-31.")
            min_d, max_d = date(2000, 1, 1), date(2030, 12, 31)
        rango = pd.date_range(start=min_d, end=max_d, freq="D")
        cal_rows = []
        for ts in rango:
            iso = ts.isocalendar()
            d = ts.date()
            cal_rows.append({
                "fecha": d,
                "anio": ts.year,
                "mes_num": ts.month,
                "mes_nombre": MESES_ES[ts.month],
                "anio_mes": f"{ts.year}-{ts.month:02d}",
                "trimestre": f"T{(ts.month - 1) // 3 + 1}",
                "anio_trimestre": f"{ts.year}-T{(ts.month - 1) // 3 + 1}",
                "semana_iso": int(iso.week),
                "anio_semana_iso": f"{iso.year}-W{iso.week:02d}",
                "dia_mes": ts.day,
                "dia_semana_num": int(iso.weekday),
                "dia_semana_nombre": DIAS_ES[int(iso.weekday)],
                "es_fin_de_semana": 1 if int(iso.weekday) >= 6 else 0,
                "tuvo_fecha_registrada": 1 if d in fechas_obs else 0,
            })
        hojas_a_escribir.append(("dim_calendario", f"Calendario continuo {min_d} a {max_d}", pd.DataFrame(cal_rows)))

    # 7) INVENTARIO COMPLETO (meta_inventario_archivos)
    inv_rows = []
    for p in archivos_repo:
        st = p.stat()
        en_excel = "SI" if p.resolve() in procesados_set else "NO (referencia/no tabular)"
        inv_rows.append({
            "ruta_relativa": ruta_rel(p),
            "extension": p.suffix.lower(),
            "bytes": st.st_size,
            "modificado_en": datetime.fromtimestamp(st.st_mtime),
            "sha256": sha256_archivo(p),
            "incluido_en_excel": en_excel,
        })
    df_inv = pd.DataFrame(inv_rows)

    # 8) ASIGNAR NOMBRES ÚNICOS, LIMPIAR Y ARMAR DICCIONARIO + CONTROL
    usados_hojas: set[str] = set()
    usados_tablas: set[str] = set()

    # Reservar nombres meta primero
    meta_hojas = [
        ("meta_control_ejecucion", "Resumen y control de exportación"),
        ("meta_diccionario_datos", "Diccionario completo de hojas y columnas"),
        ("meta_inventario_archivos", "Inventario SHA-256 de archivos del repo"),
    ]
    mapa_meta = {
        orig: (nombre_hoja_unico(orig, usados_hojas), None, desc)
        for orig, desc in meta_hojas
    }

    finales: list[tuple[str, str, str, pd.DataFrame]] = []
    dicc_rows: list[dict] = []

    for nombre_sug, desc, df_raw in hojas_a_escribir:
        hoja = nombre_hoja_unico(nombre_sug, usados_hojas)
        tabla = nombre_tabla_unico(hoja, usados_tablas)
        df_clean = limpiar_df_para_excel(df_raw, hoja, truncamientos)
        finales.append((hoja, tabla, desc, df_clean))
        tiene_tabla = "SI" if len(df_clean) >= 1 and len(df_clean.columns) >= 1 else "NO (0 filas)"
        for col in df_clean.columns:
            s = df_clean[col]
            try:
                unicos = int(s.nunique(dropna=True))
            except TypeError:
                unicos = -1
            dicc_rows.append({
                "hoja": hoja,
                "tabla_excel": tabla if tiene_tabla == "SI" else None,
                "tiene_tabla_excel": tiene_tabla,
                "origen_datos": desc,
                "filas_hoja": len(df_clean),
                "columna": col,
                "dtype_pandas": str(s.dtype),
                "nulos": int(s.isna().sum()),
                "valores_unicos": unicos,
            })

    df_dicc = limpiar_df_para_excel(pd.DataFrame(dicc_rows), "meta_diccionario_datos", truncamientos)
    df_inv_clean = limpiar_df_para_excel(df_inv, "meta_inventario_archivos", truncamientos)

    df_ctrl = pd.DataFrame([
        {"parametro": "generado_en", "valor": inicio.strftime("%Y-%m-%d %H:%M:%S")},
        {"parametro": "python_version", "valor": sys.version.split()[0]},
        {"parametro": "pandas_version", "valor": pd.__version__},
        {"parametro": "mysql_version", "valor": version_mysql},
        {"parametro": "mysql_db", "valor": cfg.get("MYSQL_DB", "")},
        {"parametro": "total_hojas_datos", "valor": len(finales)},
        {"parametro": "total_archivos_inventario", "valor": len(df_inv_clean)},
        {"parametro": "total_jsons_procesados", "valor": len(todos_jsons)},
        {"parametro": "max_balota_observada", "valor": max_balota_obs},
        {"parametro": "max_superbalota_observada", "valor": max_sb_obs},
        {"parametro": "celdas_truncadas_32700", "valor": len(truncamientos)},
        {"parametro": "alertas_count", "valor": len(alertas)},
        {"parametro": "alertas_detalle", "valor": " | ".join(alertas) if alertas else "OK"},
    ])
    df_ctrl_clean = limpiar_df_para_excel(df_ctrl, "meta_control_ejecucion", truncamientos)

    todas_para_escribir = [
        (mapa_meta["meta_control_ejecucion"][0], nombre_tabla_unico("meta_control_ejecucion", usados_tablas), mapa_meta["meta_control_ejecucion"][2], df_ctrl_clean),
        (mapa_meta["meta_diccionario_datos"][0], nombre_tabla_unico("meta_diccionario_datos", usados_tablas), mapa_meta["meta_diccionario_datos"][2], df_dicc),
        (mapa_meta["meta_inventario_archivos"][0], nombre_tabla_unico("meta_inventario_archivos", usados_tablas), mapa_meta["meta_inventario_archivos"][2], df_inv_clean),
    ] + finales

    # 9) ESCRITURA ATÓMICA CON TABLAS DE EXCEL REALES
    tmp_xlsx = OUT_XLSX.with_suffix(".tmp.xlsx")
    with pd.ExcelWriter(tmp_xlsx, engine="openpyxl") as writer:
        for hoja, tabla, _, df_out in todas_para_escribir:
            df_out.to_excel(writer, sheet_name=hoja, index=False)
            ws = writer.sheets[hoja]
            ws.freeze_panes = "A2"

            n_rows, n_cols = df_out.shape
            if n_rows >= 1 and n_cols >= 1:
                ref = f"A1:{get_column_letter(n_cols)}{n_rows + 1}"
                tab = Table(displayName=tabla, ref=ref)
                tab.tableStyleInfo = TableStyleInfo(
                    name="TableStyleMedium2",
                    showFirstColumn=False,
                    showLastColumn=False,
                    showRowStripes=True,
                    showColumnStripes=False,
                )
                ws.add_table(tab)

            # Autoajuste prudente de ancho de columnas
            muestra = df_out.head(200)
            for c_idx, col in enumerate(df_out.columns, start=1):
                largo_max = len(str(col))
                if len(muestra) > 0:
                    largos = muestra[col].map(lambda v: len(str(v)) if v is not None else 0)
                    largo_max = max(largo_max, int(largos.max()))
                ws.column_dimensions[get_column_letter(c_idx)].width = min(max(largo_max + 3, 10), 45)

    os.replace(tmp_xlsx, OUT_XLSX)

    # 10) RESUMEN COMPACTO PARA INSPECCIÓN Y SIGUIENTE PASO (DAX)
    resumen = {
        "archivo_excel": str(OUT_XLSX),
        "bytes": OUT_XLSX.stat().st_size,
        "mysql_version": version_mysql,
        "alertas": alertas,
        "celdas_truncadas": len(truncamientos),
        "hojas": [
            {
                "hoja": h,
                "tabla": t if len(d) >= 1 and len(d.columns) >= 1 else None,
                "filas": len(d),
                "columnas": list(d.columns),
                "origen": desc,
            }
            for h, t, desc, d in todas_para_escribir
        ],
    }
    OUT_SUMMARY.write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nOK -> {OUT_XLSX} ({OUT_XLSX.stat().st_size:,} bytes)")
    print(f"Resumen JSON -> {OUT_SUMMARY}")
    print(f"MySQL {version_mysql} | Hojas totales: {len(todas_para_escribir)} | Alertas: {len(alertas)} | Truncadas: {len(truncamientos)}\n")
    for item in resumen["hojas"]:
        cols_preview = ", ".join(item["columnas"][:10])
        extra = f" ... (+{len(item['columnas']) - 10})" if len(item["columnas"]) > 10 else ""
        print(f"- {item['hoja']} [{item['tabla'] or 'sin_tabla'}] | {item['filas']} filas x {len(item['columnas'])} cols | {cols_preview}{extra}")
    if alertas:
        print("\nALERTAS:")
        for a in alertas:
            print("  !", a)


if __name__ == "__main__":
    main()
