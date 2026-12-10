# Pipeline Productivo de Churn

Segunda competencia de DMEyF 2026 (comisión de los lunes). En lugar de un submit,
construimos un pipeline que procesa los datos **mes a mes**, como si el modelo
estuviera en producción, y genera:

- `output/churn_<yyyymm>.csv`: los clientes a los que marketing tiene que enviar el
  estímulo, según la estrategia campeona.
- `reportes/reporte_pipeline.html`: un reporte acumulativo que muestra cómo evolucionan los modelos.

**Autores:** Daniel Ramírez, Guillermo Toyos, Tomás Farías y Federico Ramírez.

## Reglas de la consigna

- Estrategias y modelos definidos **solo con datos de 201901 a 201912**.
- Cada archivo mensual (`input/<yyyymm>.csv`, con comas y encabezado, sin clase) se procesa
  **una sola vez**. La salida lleva `numero_de_cliente`, `probabilidad` y `enviar` (1/0).
- Al menos **dos modelos**, pero una sola recomendación por cliente.
- **15 minutos por mes**, desde que se copia el archivo hasta tener la salida y el reporte.
- Ensayo con 202001 a 202006. En clase, la cátedra trae 202007 a 202009 (con modificaciones).

## Qué pasa cuando llega un mes M

```
input/M.csv
 1. VALIDAR            mes esperado · columnas y tipos · variables rotas
 2. ACTUALIZAR         neutralizar variables rotas · features de M · clase definitiva de M-2
 3. EVALUAR Y DECIDIR  métricas de M-2 por modelo · campeón · punto de corte N
 4. PREDECIR           todos los modelos sobre M · output: el del campeón
 5. REPORTAR           reporte acumulativo a partir de la base de métricas
```

**La clase se calcula siempre para M-2.** Cuando llega M ya se sabe todo sobre M-2:
BAJA+2 si estaba en M-1 y no está en M; BAJA+1 si no estaba en M-1 ni está en M;
CONTINUA si está en M (incluye al que faltó en M-1 y volvió). Es definitiva: nunca se
reescribe.

**Validación en tres niveles:**

| Nivel | Qué lo dispara | Qué hace |
|---|---|---|
| Stop | Mes duplicado o fuera de orden, archivo ilegible, falta `numero_de_cliente`, la mayoría de las filas trae otro `foto_mes` | Frena sin tocar nada |
| Alerta | Variable rota, columna faltante, tipo incorrecto, caída fuerte de clientes | Pone NA, lo registra y sigue |
| Alerta | Drift fuerte (PSI ≥ 0,25 contra 2019) | Solo lo registra: la variable no se toca |
| Info | Drift moderado (PSI ≥ 0,10), columna nueva | Solo lo registra |

**2019 se trata igual que 2020.** `herramientas/inicializar.py` pasa cada mes de 2019 por el
mismo detector de variables rotas (`validar._chequear_variables`, con los umbrales de
`config.yaml`) y las deja en NA antes de guardar el crudo y de calcular las features: así
una variable rota de 2019 no llega como cero falso al entrenamiento ni a los lags y deltas.
La referencia de 2019 se arma antes, con los datos como vienen. Qué se neutralizó en cada
mes queda en la salida de `inicializar.py` (`datos/inicializar.log`), no en la tabla
`validacion` ni en el reporte.

## Cómo se corre

Instalación, una sola vez:

```bash
conda env create -f environment.yml
```

### Procedimiento

Todo en la terminal, desde la raíz del repo. Los comandos son de bash (Git Bash en
Windows); para PowerShell, ver la nota de los logs en el paso 4.

**Paso 0. Activar el entorno** (cada vez que se abre la terminal).

```bash
conda activate dmeyf-cp02
```

**Paso 1. Revisar `config.yaml`** (ver "Opciones en config.yaml", abajo).

**Paso 2. Preparar 2019 y el calentamiento** (una vez, o cuando cambien las features o
los modelos). Construye el estado inicial con 2019 y lo guarda como snapshot.

```bash
python -u herramientas/inicializar.py 2>&1 | tee datos/inicializar.log
```

- Puede tardar horas, dependiendo del computador donde se corra. La primera vez también descarga el dataset completo (~700 MB).
- Al cargar 2019 neutraliza sus variables rotas y dice cuáles.
- Si se corta, se vuelve a correr: lo terminado se saltea.
- Al terminar deja `reportes/reporte_pipeline.html` desde sep-19.

**Paso 3. Armar los archivos de 202001 a 202006** (una vez).

```bash
python herramientas/preparar_inputs.py
```

Deja `202001.csv` a `202006.csv` en `datos/inputs_prueba/`. Hay que procesarlos todos, en
orden, antes de la clase: la cátedra trae 202007 a 202009 y el pipeline espera que el
último mes procesado sea 202006.

**Paso 4. Correr un mes** (se repite por cada mes, en orden).

```bash
cp datos/inputs_prueba/<yyyymm>.csv input/
python -u correr_pipeline.py 2>&1 | tee datos/pipeline_<yyyymm>.log
```

En clase, en lugar de `datos/inputs_prueba` va la carpeta donde dejes los archivos de la cátedra.

- `output/churn_<yyyymm>.csv`: la salida del mes.
- `reportes/reporte_pipeline.html`: el reporte acumulativo (se abre en el navegador, ver paso 5).
- Al terminar, el csv del mes pasa a `input/procesados/`.

Logs en PowerShell 5.1: `tee` guarda el archivo en otra codificación y los acentos se ven
mal. En su lugar (la primera línea, una vez por terminal; igual para `inicializar.py`, con
`datos/inicializar.log`):

```powershell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
python -u correr_pipeline.py | Tee-Object -Variable salida
$salida | Out-File -Encoding utf8 datos/pipeline_<yyyymm>.log
```

**Paso 5. Ver reporte** (una vez).

```bash
python -m http.server 8000 --directory reportes
```

Se corre en otra terminal, desde la raíz del repo, y queda ocupada mientras el servidor
está prendido (se corta con Ctrl+C). Abrir en el navegador
`http://localhost:8000/reporte_pipeline.html`; si el pipeline corre en la VM, hace falta
el túnel del puerto 8000 a la máquina propia. Cada vez que se procese un mes nuevo sólo hay que refrescar el navegador y el reporte se actualiza.

**Paso 6. Volver a empezar** (sin repetir inicializar). `resetear` borra `estado/`,
`output/`, `reportes/` y los csv de `input/procesados/`: los originales tienen que estar en
otro lado (`datos/inputs_prueba/`, o la carpeta de los archivos de la cátedra).

Antes de resetear, se puede guardar el ensayo: `archivar_ensayo.py` copia el reporte, los
outputs y los logs a `ensayos/<MMDD>_<nn>_E-<estrategias>_<init|pipeline>/` y deja un
`notas.md` con un resumen del ensayo (campeón, envíos, alertas y minutos de cada mes) para
completar (con `--init`, después de una inicialización; `--probar` muestra qué haría).

```bash
python herramientas/archivar_ensayo.py             # opcional: guarda el ensayo antes de resetear
python herramientas/resetear.py                    # vuelve al final de inicializar
python herramientas/resetear.py --deshacer         # deshace solo el último mes
python herramientas/resetear.py --hasta <yyyymm>   # deshace hasta que el último sea ese mes
python herramientas/resetear.py --desde-cero       # borra también estado_inicial/: hay que volver a inicializar
python herramientas/resetear.py --si               # sin preguntar (vale con cualquiera de los cuatro)
```

`--desde-cero` hace falta cuando cambia algo que `inicializar` no detecta solo (su huella
mira el `.py` de cada modelo y `features.py`): `inicializar.py`, `funciones_comunes.py` o
`config.yaml`. No toca `datos/`.

`resetear` solo deshace meses de 2020 en adelante (por ejemplo, volver a junio después de
correr julio a septiembre en clase). Deshacer un mes borra su output y su csv de
`input/procesados/`: para volver a correrlo, se copia de nuevo a `input/` desde el original.

### Opciones en config.yaml

Las que se ajustan con el análisis de 2019:

| Opción | Hoy | Qué es |
|---|---|---|
| `campeon.margen` | `0.04` | Por cuánto tiene que ganar la retadora para pasar a campeona |
| `corte.ventana_vecinos` | `200` | El ±k del corte por vecinos |
| `alertas.caida_ambas` / `caida_meses` | `0.10` / `3` | Alerta "caen las dos" |
| `validacion: …` | varios | Umbrales de validación (STOP, alertas, drift) |

`modelos:` dice qué estrategias corren (comentar una con `#` la desactiva; una que no se
calentó necesita repetir inicializar). Si se cambia para una prueba, no se commitea.

### Si una corrida se cae

Cada corrida escribe primero en `estado/staging/<yyyymm>/`, y cada etapa terminada deja
una marca. La base oficial recién se actualiza al final (commit). Si algo falla, se
vuelve a correr `correr_pipeline.py` y retoma desde la etapa donde quedó; la base nunca
queda a medio escribir. Con `--desde <etapa>` se fuerza a repetir desde una etapa (por
ejemplo, después de corregir código), y con `--reiniciar-mes` se descarta lo hecho y el
mes empieza de cero.

## Estructura

```
config.yaml           rutas, umbrales, ganancia y modelos: todo lo que se ajusta sin tocar código
correr_pipeline.py    el comando que se corre en clase: procesa el mes que está en input/

herramientas/         preparar y operar el entorno, más las funciones comunes
  inicializar.py      estado inicial con 2019 (una vez)
  resetear.py         vuelve al estado inicial (cada vez que se quiere empezar de nuevo)
  preparar_inputs.py  archivos de ensayo 202001-202006 (una vez)
  archivar_ensayo.py  guarda un ensayo en ensayos/ (antes de resetear)
  funciones_comunes.py  lo que usan varios archivos (por ejemplo, sumar_meses): se importa, no se copia

pipeline/
  validar.py          etapa 1
  actualizar.py       etapa 2: neutralizar y clase de M-2
  features.py         etapa 2: feature engineering
  evaluar.py          etapa 3
  predecir.py         etapa 4
  reportar.py         etapa 5
  base_datos.py       único lugar que lee y escribe el estado (staging y commit incluidos)

modelos/
  modelo_a.py         H2c-US: 6 meses, BAJA+3, ensamble de 10 semillas, reentrenable
  modelo_b.py         H9-US: 4 meses, BAJA+3, ensamble de 10 semillas, reentrenable
  entrenados/         los modelos entrenados (.txt de LightGBM); no se suben a GitHub

exploracion/          pruebas del grupo, solo con datos 2019; lo que funciona pasa a pipeline/
ensayos/              ensayos archivados (archivar_ensayo.py); no se suben a GitHub
recursos/             material de trabajo del grupo: instructivo de GitHub, esquema del pipeline e informe

input/  output/  reportes/
estado/  estado_inicial/   el estado del pipeline y su snapshot; no se suben a GitHub
datos/                     el dataset completo de la cátedra y los inputs de prueba; no se sube
```

**Agregar un modelo:** copiar `modelos/modelo_a.py` como `modelo_c.py`, cambiar la receta
(las constantes del principio) y sumarlo en `config.yaml`. El pipeline no se toca.

**Estrategia de modelos:** salen de los experimentos colaborativos (`MODELOS_PRODUCCION.md`).
A (H2c-US) y B (H9-US) se reentrenan todos los meses con los 6 y los 4 meses con clase que
terminan en M-2: recencia, BAJA+3 como positiva, 10% de CONTINUA (una muestra por semilla) y
un ensamble de 10 semillas. Las dos predicen todos los meses. Arranca como campeona la de mayor ganancia en el test de
oct-19 del calentamiento, y el campeón cambia si la retadora le gana en la curva de M-2
por más del margen de `config.yaml`.
