# ML.Millonario — Arquitectura y Manual de Operaciones (OCI + Mac + GitHub + Power BI)

Documento de referencia operativa del nodo `english-class-club-vnic` (Oracle Cloud) y su integración con el Mac local, GitHub y Power BI.

> **Nota de seguridad:** Este documento NO incluye llaves privadas, contraseñas ni tokens. Todas las credenciales viven exclusivamente en `~/.ssh/` y `.env` (excluidos de Git).

---

## 1. Resumen Ejecutivo de Infraestructura

| Componente | Ubicación / Detalle | Estado en reposo (24/7) | Rol |
| :--- | :--- | :--- | :--- |
| **VM Oracle Cloud** | `english-class-club-vnic` (`x86_64`, `952 MiB` RAM, `2.0 GiB` Swap) | Encendida 24/7 | Nodo compartido para API + ML |
| **Servicio Principal** | `english-club-api.service` + `nginx.service` | Activos (`~43 MiB` RSS) | Atención HTTP/HTTPS en puertos `80/443` |
| **ML.Millonario** | `/opt/ml-millonario` (`uv` + Python 3.15.2) | **`0 MB` en RAM** | Despierta bajo demanda o por `cron` |
| **Base de Datos** | `data/ml_millonario.db` (**SQLite WAL**) | **`0 MB` en RAM** | `seguimiento_sorteos` y `archivo_informes` |
| **Almacenamiento Backups** | `/mnt/roundking/backups/` (`/dev/sdb1`, `145G`, `73G` libres) | Rotación 14 días | Respaldos aislados por proyecto |
| **Sincronización BI** | `docs/bi/fact_*.csv` en GitHub (`main`) | Estático (0 MB) | Ingesta incremental para Power BI |
| **Control Mac** | Función `mlm` en `~/.zshrc` + llave restringida | Local | Administración y sincronización rápida |

---

## 2. Diagramas de Flujo y Arquitectura

### A. Arquitectura General (Dual Mac ↔ OCI ↔ GitHub ↔ Power BI)

```mermaid
flowchart LR
    subgraph MAC["Mac Local (zsh / VS Code)"]
        M_CMD["Comando: mlm"]
        M_KEY["Llave restringida\nid_ed25519_mlm_remoto"]
        M_REPO["Repo Local\nML.Millonario (MySQL opcional)"]
    end

    subgraph OCI["Oracle Cloud: english-class-club-vnic"]
        SSH["SSH Puerto 22\n(solo llave, sin password)"]
        MLM["/opt/ml-millonario/mlm.sh\n(Lista blanca de comandos)"]
        CAGE["systemd-run\nMemoryMax=450M | CPUQuota=60%"]
        RUN["run_oci.sh\n(flock + 1 hilo CPU)"]
        SQLITE[("SQLite WAL\ndata/ml_millonario.db")]
        BKP[("/mnt/roundking/backups/\n(rotación 14 días)")]
        CRON["Cron\nMar/Jue/Dom 11:00 UTC"]
        API["english-club-api\n+ nginx (80/443)"]
    end

    subgraph GH["GitHub (Oxpol85/ML.Millonario)"]
        MAIN["Rama main\ndocs/ + reports/ + data/"]
        CSV["docs/bi/\nfact_sorteos_historico.csv\nfact_predicciones_100.csv"]
        PAGES["GitHub Pages\n(Portal Web / Resultados)"]
    end

    PBI["Power BI Desktop / Service"]

    M_CMD -->|"mlm estado / full / backup"| M_KEY
    M_KEY --> SSH --> MLM
    CRON -->|"full-push && backup"| MLM
    MLM --> CAGE --> RUN
    RUN --> SQLITE
    MLM -->|"backup consistente .backup()"| BKP
    RUN -->|"Deploy Key (id_ed25519_mlm)"| MAIN
    MAIN --> CSV
    MAIN --> PAGES
    M_CMD -->|"mlm sync (git pull)"| MAIN
    M_REPO <--> MAIN
    CSV -->|"URL Raw GitHub"| PBI
```

### B. Flujo Interno de una Corrida (`run_oci.sh`)

```mermaid
flowchart TD
    A["Inicio: mlm.sh full-push"] --> B["Bloqueo flock\n(/tmp/ml_millonario.lock)"]
    B --> C["[1/4] descarga_historial_baloto.py\nActualiza data/historico_baloto.csv"]
    C --> D["[2/4] Ensamble ML (1 hilo CPU)\nanalizar_ml.py -> red_neuronal_mlp.py\ncomparar_rf_vs_mlp.py -> auditoria_profunda.py\nmotor_estandar_loteria.py"]
    D --> E["[3/4] SQLite + Reportes + BI\nportfolio_ds.py\narchivar_historico.py --modo live --zip\ngenerar_resultados_html.py\nbi_exports/append_sorteo_bi.py"]
    E --> F{"¿Tiene --push?"}
    F -->|Sí| G["[4/4] git add docs/ data/historico_baloto.csv\nreports/bitacora_seguimiento.csv reports/diagnostico_ml.json"]
    G --> H["git commit && git push origin main"]
    F -->|No| I["Modo seguro: sin push"]
    H --> J["mlm.sh backup -> /mnt/roundking/backups/ml-millonario/"]
    I --> K["Fin: regresa a 0 MB en RAM"]
    J --> K
```

---

## 3. Mapa de Scripts y Compatibilidad Dual

* **`run.sh`** *(Legacy Mac)*: Script `zsh` para entorno local con MySQL y apertura automática del navegador (`open`). **No se usa en OCI.**
* **`run_oci.sh`** *(Motor Servidor)*: Script `bash` con `flock`, `OMP_NUM_THREADS=1`, `JOBLIB_MULTIPROCESSING=0` y soporte `--skip-ml` / `--push`.
* **`mlm.sh`** *(Controlador Único)*: Interfaz segura con lista blanca (`estado | rapido | full | full-push | backup | logs`). Envuelve a `run_oci.sh` en `systemd-run`.
* **Soporte Dual SQLite/MySQL**: Controlado por `.env` en el servidor (`DB_BACKEND=sqlite` y `SQLITE_PATH=/opt/ml-millonario/data/ml_millonario.db`). En el Mac, sin `.env`, el código mantiene `mysql` por defecto.
* **Semillado idempotente BI**: `bi_exports/append_sorteo_bi.py` precarga `docs/bi/*.csv` antes de agregar filas nuevas, evitando pérdida de histórico si no existe el `.xlsx` local.

---

## 4. Comandos Globales de Operación

### A. Desde tu Mac (`zsh`) — Uso diario

| Comando | Qué hace |
| :--- | :--- |
| `mlm estado` | Muestra RAM, disco (`/` y `/mnt/roundking`), estado de `english-club-api`/`nginx`, conteos SQLite y último sorteo. |
| `mlm sync` | Ejecuta `git pull --ff-only` en tu repo local y confirma filas de CSVs y fechas de HTML/JSON. |
| `mlm full` | Dispara `full-push` (\~13 min) + `backup` en OCI, hace `git pull` en tu Mac y confirma datos. |
| `mlm rapido` | Regenera SQLite, HTML, archivo y CSV BI en el servidor sin reentrenar los modelos ML. |
| `mlm backup` | Toma snapshot SQLite consistente en `/mnt/roundking/backups/ml-millonario/`. |
| `mlm logs` | Muestra los últimos logs de `systemd` (`mlm-job`) y las últimas 25 líneas de `logs/cron.log`. |

### B. Desde el Servidor Ubuntu (`/opt/ml-millonario`)

| Comando | Qué hace |
| :--- | :--- |
| `/opt/ml-millonario/mlm.sh estado` | Diagnóstico completo de recursos, servicios, SQLite y Git. |
| `/opt/ml-millonario/mlm.sh rapido` | Corrida rápida enjaulada (`--skip-ml`, sin push). |
| `/opt/ml-millonario/mlm.sh full` | Corrida completa enjaulada (descarga + ML, sin push). |
| `/opt/ml-millonario/mlm.sh full-push` | Corrida completa con publicación automática en GitHub. |
| `/opt/ml-millonario/mlm.sh backup` | Backup consistente `.backup()` con rotación de 14 días. |
| `crontab -l` | Ver tareas automáticas activas. |
| `systemctl is-active english-club-api.service nginx.service` | Verificar que los servicios 24/7 estén activos. |

### C. Desde cualquier otro ordenador autorizado (llave restringida)

```bash
ssh -i ~/.ssh/id_ed25519_mlm_remoto -o IdentitiesOnly=yes ubuntu@english-class-club.duckdns.org estado
ssh -i ~/.ssh/id_ed25519_mlm_remoto -o IdentitiesOnly=yes ubuntu@english-class-club.duckdns.org full-push
ssh -i ~/.ssh/id_ed25519_mlm_remoto -o IdentitiesOnly=yes ubuntu@english-class-club.duckdns.org backup
```

*(Esta llave tiene `command="/opt/ml-millonario/mlm.sh",no-port-forwarding,no-agent-forwarding,no-pty,no-X11-forwarding`: no permite abrir shell libre ni tocar `english-club-api`.)*

---

## 5. Cronograma de Automatización (`crontab` en UTC)

| Proyecto | Horario Servidor (UTC) | Equivalente Colombia (COT) | Destino de Backup |
| :--- | :--- | :--- | :--- |
| **`english-club-api`** | Diario `0 3 * * *` | Todos los días `10:00 PM` | `/mnt/roundking/backups/english-club-api/` |
| **`ML.Millonario`** | `0 11 * * 0,2,4` | Domingos, Martes y Jueves `6:00 AM` | `/mnt/roundking/backups/ml-millonario/` |

---

## 6. Rutas Clave de Datos y BI

* **Base SQLite activa:** `/opt/ml-millonario/data/ml_millonario.db`
* **Log del cron:** `/opt/ml-millonario/logs/cron.log`
* **CSV histórico para Power BI:** `docs/bi/fact_sorteos_historico.csv` (`1084` sorteos + cabecera)
* **CSV predicciones para Power BI:** `docs/bi/fact_predicciones_100.csv` (`#2754` y `#2755` + cabecera)
* **Bitácora de seguimiento:** `reports/bitacora_seguimiento.csv`
* **Portal web publicado:** `docs/index.html`, `docs/resultados.html`, `docs/biblioteca.html`

---

## 7. Checklist de Seguridad y Mantenimiento

* \[x\] `passwordauthentication no` y `permitrootlogin without-password` activos en SSH.
* \[x\] Llaves privadas (`english-club.key`, `id_ed25519_mlm_remoto`) fuera de Git.
* \[x\] Deploy Key `id_ed25519_mlm` exclusiva para `Oxpol85/ML.Millonario`.
* \[x\] Backups SQLite consistentes validados con `PRAGMA integrity_check` (`ok`).
* \[ \] Guardar copia de respaldo de `english-club.key` e `id_ed25519_mlm_remoto` en gestor de contraseñas.