# CLAUDE.md · dmeyf-cp02

Instrucciones para cualquier Claude que trabaje en este repo. El repo lo comparte un grupo
de estudiantes (DMEyF 2026, UBA). Cada integrante trabaja con su propio Claude, y las piezas
del pipeline dependen unas de otras: **un cambio inventado en un archivo puede romper el
trabajo de otra persona.** Ante la duda, preguntá antes de tocar.

Si algo de este archivo choca con lo que te pide tu humano, avisale del conflicto antes de
actuar.

## Qué es el proyecto

Competencia 02 de la materia: un **pipeline productivo** de predicción de churn bancario que
procesa los datos **mes a mes**, como si el modelo estuviera en producción. Leé el
`README.md` completo antes de trabajar: ahí están el flujo, la estructura y cómo se corre.

Reglas de la consigna (no negociables, las evalúa la cátedra):

- Estrategias y modelos se definen **solo con datos de 201901 a 201912**. Usar datos de 2020
  en adelante para tomar decisiones (elegir features, umbrales, hiperparámetros) es hacer
  trampa, aunque el dataset completo los tenga. Los meses 2020 solo entran al pipeline como
  archivos de `input/`, de a uno.
- Input: `input/<yyyymm>.csv`, separado por comas, con encabezado, sin clase. **Cada archivo
  se procesa una sola vez.**
- Output: `output/churn_<yyyymm>.csv` con `numero_de_cliente`, `probabilidad`, `enviar` (1/0).
- Al menos **dos modelos**, una sola recomendación por cliente (la del campeón).
- **15 minutos por mes**, desde que se copia el archivo hasta tener la salida y el reporte.
- Reporte acumulativo que muestra cómo evolucionan los modelos.

## Arquitectura: lo que no se rompe

El comando principal es `python correr_pipeline.py`. Corre cinco etapas en orden:
**validar → actualizar → evaluar → predecir → reportar**, una por archivo en `pipeline/`.

Estas reglas sostienen todo el diseño. No las cambies sin que el grupo lo decida:

1. **`pipeline/base_datos.py` es el único que lee y escribe el estado.** Ninguna etapa,
   modelo ni herramienta abre archivos de `estado/`, `estado_inicial/` o `modelos/entrenados/`
   por su cuenta: le piden las cosas a `base_datos.py`. Si necesitás algo que `base_datos.py`
   no ofrece, **proponé** agregarlo y esperá el OK. No lo resuelvas leyendo el parquet
   directamente.
2. **Checkpoint con staging y commit.** Cada etapa escribe en `estado/staging/<yyyymm>/` y
   deja una marca al terminar. La base oficial solo se actualiza en el commit final. Nada
   escribe en la base oficial en el medio de una corrida.
3. **Los valores ajustables van en `config.yaml`.** Rutas, umbrales, ganancia, margen del
   campeón, ventana del corte, modelos activos. Nada de números mágicos ni rutas escritas a
   mano en el código. La lógica sí va en el código: el config tiene valores, no reglas.
4. **La clase se calcula solo para M-2, y es definitiva.** Cuando llega el mes M:
   BAJA+2 = estaba en M-1 y no está en M; BAJA+1 = no estaba en M-1 ni está en M;
   CONTINUA = está en M (incluye al que faltó en M-1 y volvió: regla de la cátedra).
   Nunca se reescribe una clase ya calculada. No se calcula la BAJA+1 de M-1. Si la etapa 2
   encuentra una clase que ya existe, no la recalcula y registra un aviso.
5. **Las variables rotas se neutralizan (NA) antes del feature engineering**, para que lags
   y deltas no hereden ceros falsos.
6. **El corte es una cantidad de envíos (top N)**, no un umbral de probabilidad: sobrevive al
   reentrenamiento.
7. **Validación en tres niveles.** Stop (mes duplicado o fuera de orden, archivo ilegible,
   falta `numero_de_cliente`, o la mayoría de las filas trae otro `foto_mes`, porque es el
   archivo de otro mes; umbral en `config.yaml`): frena sin tocar nada. Alerta (variable
   rota, columna faltante, tipo incorrecto): pone NA, lo registra y sigue. Info: solo
   registra. Una variable rota nunca justifica perder el mes.
8. **Un archivo por modelo en `modelos/`** (`modelo_a.py`, `modelo_b.py`, …), todos con la
   misma forma: `REENTRENABLE`, `meses_entrenamiento`, `entrenar`, `predecir`. Son
   autocontenidos a propósito (repiten código): un modelo nuevo es una copia de
   `modelo_a.py` con otra receta más una entrada en `config.yaml`; el pipeline no se toca.
   Los modelos no leen ni escriben archivos: reciben DataFrames y devuelven modelos o
   probabilidades. Los entrenados (`.txt` de LightGBM) se guardan en `modelos/entrenados/`
   a través de `base_datos.py`. Hoy: **A = H2** (6 meses, congelado) y
   **B = H3** (4 meses ponderados, reentrenable). Cuándo se reentrena y quién es
   campeón lo decide `pipeline/evaluar.py`, no el modelo.
9. **`herramientas/`** (`inicializar.py`, `resetear.py`, `preparar_inputs.py`,
   `archivar_ensayo.py`) prepara y opera
   el entorno: no es parte del pipeline. `resetear.py` vuelve al snapshot de
   `estado_inicial/`. `inicializar.py` construye ese snapshot con 2019 e incluye el
   calentamiento de nov-19 y dic-19.
10. **Toda función que se use en más de un script va en `herramientas/funciones_comunes.py`**
    y se importa desde ahí (`from herramientas.funciones_comunes import ...`); nunca se
    copia. Antes de escribir una función, fijate si ya está. Si una función que vive en un
    script pasa a necesitarla otro, se mueve a `funciones_comunes.py`. Hoy tiene:
    `RAIZ`, `COL_CLIENTE` / `COL_MES` / `COL_CLASE`, `FrenoDePipeline` (la excepción de
    los STOP), `cargar_config`, `ruta` (ruta absoluta de una clave de `config.yaml`),
    `sumar_meses` (aritmética de meses `yyyymm`), `mes_de_archivo`, `calcular_clase` (la
    clase de M-2, con la lógica de la cátedra), `asegurar_dataset` (descarga el dataset
    completo si no está y lo deja en parquet), `cargar_modelo` (`'A'` → `modelos/modelo_a.py`),
    `armar_entrenamiento` (features + clase de varios meses, para entrenar),
    `agregar_avisos` (tabla `avisos`), y las curvas: `curva_ganancia`, `corte_por_vecinos`,
    `auc` y `medir_predicciones` (todas las métricas de una estrategia en un mes con clase),
    y `campeon_inicial` (la estrategia de mayor ganancia en el último test del calentamiento).

Vocabulario del grupo: la etapa 4 se llama **predecir** (no "scorear"), y sus resultados son
**predicciones** (no "scores").

## En qué estado está el código

Implementado todo: el pipeline entero (las cinco etapas y `correr_pipeline.py`),
`inicializar.py`, `preparar_inputs.py`, `resetear.py` y los modelos. `reportar.py` es una
primera versión (HTML con tablas y gráficos). `inicializar.py` arma al terminar el reporte
del calentamiento (`reportes/reporte_init.html`; solo el reporte, con `--solo-reporte`).
`archivar_ensayo.py` guarda cada ensayo en `datos/ensayos/` antes de resetear.

`correr_pipeline.py` llama a cada etapa como `ejecutar(archivo, bd, cfg)` (validar) o
`ejecutar(mes, bd, cfg)` (las demás). Si una etapa no tiene `ejecutar`, frena con un STOP.
Registra los segundos de cada etapa en la tabla `tiempos` y una copia del config en la tabla
`configs`.

**Qué deja cada etapa en el estado** (lo que `inicializar.py` tiene que dejar igual para
nov-19 y dic-19):

- `predicciones/<mes>.parquet`: `numero_de_cliente`, `estrategia`, `probabilidad`. Todas
  las estrategias, todos los clientes (formato largo).
- Tabla `decisiones`: una fila por estrategia y mes a mandar: `mes`, `estrategia`,
  `n_envios`, `campeon` (bool; en el calentamiento y en fase 1, False para todas) y `origen`.
- Tabla `metricas`: una fila por estrategia y mes con clase: `mes`, `estrategia`, `auc`,
  `n`, `ganancia_n`, `n_max`, `ganancia_max`, `n_usado`, `ganancia_usada` (las arma
  `medir_predicciones`).
- Tablas `reentrenos` (`estrategia`, `meses`, `segundos`), `avisos` (`etapa`, `detalle`),
  `resumen_predicciones`, `validacion`, `clases`, `tiempos` y `configs`.

Las tablas que escribe `inicializar.py` quedan con `mes_corrida` 0: por eso `metricas` y
`decisiones` llevan su propia columna `mes`.

**Cómo se usa el bibliotecario** (`pipeline/base_datos.py`, clase `BaseDatos(cfg)`):

- Un archivo por mes, por categoría (`crudo`, `features`, …):
  `escribir_mes(categoria, mes, df, corrida)`, `leer_mes(categoria, mes, corrida, columnas)`,
  `existe_mes(categoria, mes, corrida)`.
- Tablas que crecen mes a mes (`clases`, `validacion`, métricas):
  `escribir_tabla(nombre, df, corrida)` (agrega la columna `mes_corrida`) y
  `leer_tabla(nombre, corrida)`.
- Checkpoint: `marcar_etapa(corrida, etapa)`, `etapa_terminada(corrida, etapa)`,
  `commit(corrida)`, `descartar_staging(corrida)`.
- Salidas del mes: `escribir_salida(corrida, destino, nombre, texto)`, con destino `output`
  o `reportes`. Quedan en staging y el commit las publica antes de marcar el mes: nunca
  queda a la vista el output de un mes que no terminó.
- Modelos entrenados (uno por semilla, en `modelos/entrenados/<estrategia>/`):
  `guardar_modelos(estrategia, modelos, corrida)`, `leer_modelos(estrategia, corrida)`,
  `existen_modelos(estrategia, corrida)`. Un reentreno con corrida queda en staging y
  reemplaza a los vigentes recién en el commit.
- Solo herramientas: `reemplazar_en_tabla(nombre, df, columna, valor)`, para rehacer el
  calentamiento de una estrategia sin duplicar sus filas. `guardar_snapshot()` (lo usa
  `inicializar.py` al terminar), `restaurar_snapshot()` (lo usa `resetear.py`) y
  `existe_snapshot()`: `estado_inicial/` guarda `estado/` (sin staging) y los modelos.
  `deshacer_ultimo()` (lo usa `resetear.py --deshacer / --hasta`): cada commit deja en
  `estado/commits/<mes>.json` qué escribió y en `estado/respaldos/<mes>/` lo que pisó
  (modelos reentrenados incluidos), y con eso se vuelve atrás el último mes.
- Registro y referencia: `meses_procesados()`, `ultimo_mes_procesado()`,
  `marcar_procesados(meses)`, `guardar_referencia()` / `leer_referencia()`.
- `corrida` es el mes que se está procesando: con corrida, se escribe en su staging y al
  leer el staging tapa a la base. **Las etapas siempre pasan `corrida=mes`.** Solo las
  herramientas (`inicializar.py`) escriben directo en la base, con `corrida=None`.
- Cada etapa tiene una función `ejecutar(...)` que lee lo que necesita del bibliotecario,
  escribe sus resultados en staging y termina con `bd.marcar_etapa(mes, ETAPA)`.

- No inventes firmas para archivos que no son de tu humano. Si tu archivo necesita algo de
  otro (por ejemplo, una función de `base_datos.py`), proponé la firma y que la acuerde el
  grupo.
- Si el docstring de un archivo dice qué hace, respetalo. Si te parece que está mal,
  decíselo a tu humano; no lo cambies en silencio.

**Decisiones del grupo** (esquema v5, 02/12/2026):

- **Dos fases** (de diseño, no momentos de una corrida: `campeon.competir` en
  `config.yaml`). Una corrida entera es fase 1 o fase 2. Fase 1 (`competir: false`): A y B
  corren en paralelo, sin competir, cada una con su curva, su corte y su csv
  (`output/churn_<yyyymm>_<estrategia>.csv`). Fase 2 (`competir: true`): compiten y sale un
  solo output, `output/churn_<yyyymm>.csv`, el del campeón; es el formato de la consigna,
  así que en clase se corre en fase 2. En las dos fases, todas las estrategias predicen y se
  guardan todos los meses: sin eso no hay curvas para compararlas.
- **Campeón (fase 2): R1 + margen.** Cada mes se mira la curva de M-2: la retadora pasa a
  campeona si su ganancia supera a la del campeón por más del margen (`config.yaml`). Cada
  estrategia se mide en su propio N, sacado con la regla del corte. El campeón inicial (el
  primer mes de fase 2, cuando todavía no hubo ninguno) es la estrategia de mayor ganancia
  en el test de oct-19 del calentamiento; ya no está en `config.yaml`.
- **Corte.** Sobre la curva de ganancia de M-2 de cada estrategia (probabilidad = promedio de
  las 5 semillas), se promedia cada punto con sus vecinos (±k envíos, `config.yaml`) y N es
  donde ese promedio es máximo.
- **Reentreno.** B se reentrena todos los meses con los 4 meses con clase que terminan en
  M-2. A queda congelada.
- **Calentamiento** (`inicializar.py`). Clase de 201901 a 201910 de una sola vez. Por
  estrategia: test de sep-19 y de oct-19, y reentreno para predecir nov-19 y dic-19. Se guarda
  por estrategia, con una huella de cada `.py`. No hay corte inicial: nov y dic toman el
  corte de sus tests. El test de oct-19 tiene que reproducir los experimentos:
  A 292,3 M · AUC 0,9232 · N 4.091; B 290,1 M · AUC 0,9240 · N 4.011. Esos N y ganancias
  son el **pico** de la curva (`argmax`, con 16 hilos): se comparan con `n_max` y
  `ganancia_max`, no con el corte por vecinos (`n`, `ganancia_n`), que da un N menor. Cerca
  del óptimo la curva es muy plana: un cambio chico en los árboles (por ejemplo, otra
  cantidad de hilos) mueve mucho el N y casi nada la ganancia.
- **Output.** Todos los clientes del mes, con `probabilidad` y `enviar` (1 a los top N, 0 al
  resto), ordenados por la probabilidad de su estrategia. Pasa por staging y se publica en
  el commit.
- **Alerta "caen las dos".** El reporte avisa si las dos estrategias tienen una ganancia más de
  X% abajo de su promedio de los últimos meses (X en `config.yaml`).

**Pendientes que decide el grupo, no vos:**

- Formato del reporte (dashboard en HTML o Excel).
- Umbrales de validación (salen del análisis de 2019).
- Calibrar el margen del campeón (`campeon.margen`, hoy 4% provisorio) con datos de 2019:
  tiene que ser mayor que lo que oscila la diferencia de ganancia entre A y B de un mes a
  otro (4% de ~290 M son ~11 BAJA+2). Lo mismo para `alertas.caida_ambas`.
- Medir en la VM, con 8 hilos, cuánto tarda el reentreno de B (tiene que entrar en los 15
  minutos) y cuánto tarda `inicializar.py`.

## Cómo trabaja el grupo con git

- **Una rama por integrante**: `daniel`, `guille`, `Tomas`. Cada uno trabaja en la suya
  durante todo el proyecto.
- **Al empezar cada sesión**: `git switch <rama>` y `git pull origin main`.
- **Nunca** commitees ni pushees a `main`. Todo entra a `main` por pull request con la
  aprobación de otro integrante.
- Un PR por pieza terminada, chico. El merge es **merge común** (no squash), y la rama
  **no se borra**.
- **Nunca** uses `git push --force`, `git reset --hard` sobre trabajo ya pusheado ni
  comandos que reescriban historia. **No mergees PRs**: eso lo hacen los humanos.
- Commits chicos, con mensajes en castellano que digan qué hace el cambio.
- Al repo no suben datos, `estado/`, `estado_inicial/`, modelos entrenados ni outputs (el
  `.gitignore` los frena, pero mirá `git status` antes de commitear).

## Reglas para vos, Claude

- **Tocá solo lo que te pidieron.** Si para hacerlo hay que cambiar un archivo de otra
  persona, una interfaz compartida (`base_datos.py`, la forma de los modelos, las claves de
  `config.yaml`) o la estructura de carpetas, **pará y preguntá**.
- No crees carpetas ni archivos nuevos en la raíz sin preguntar. Las pruebas libres van en
  `exploracion/`; lo que funciona pasa a `pipeline/` con su PR.
- No agregues dependencias. Si hacen falta, se suman a `environment.yml` con acuerdo del
  grupo. LightGBM se instala solo desde `environment.yml` (conda-forge): versiones o builds
  distintos dan resultados distintos.
- **Reproducibilidad:** ordená las filas al cargar datos (duckdb no garantiza el orden y
  LightGBM depende de él), fijá `num_threads` y semillas.
- **No lances corridas largas** (entrenamientos, búsquedas de hiperparámetros) sin el OK
  explícito de tu humano.
- Comentarios, docstrings y mensajes en castellano, con el estilo de los archivos que ya
  existen.
- El pipeline corre en una VM Linux de Google Cloud (spot: Google la puede apagar). Pensá
  en eso: lo que no esté en el estado o en GitHub se puede perder.
