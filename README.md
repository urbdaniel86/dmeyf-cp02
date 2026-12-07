# dmeyf-cp02 · Pipeline Productivo de Churn

Segunda competencia de DMEyF 2026 (comisión de los lunes). En lugar de un submit,
construimos un pipeline que procesa los datos **mes a mes**, como si el modelo
estuviera en producción, y genera:

- `output/churn_<yyyymm>.csv`: los clientes a los que marketing tiene que enviar el
  estímulo, según la estrategia campeona.
- `reportes/`: un reporte acumulativo que muestra cómo evolucionan los modelos.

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
 3. EVALUAR Y DECIDIR  métricas de M-2 por modelo · campeón · reentrenar o no · corte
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
| Info | Drift moderado, columna nueva | Solo lo registra |

## 2019 también se neutraliza

Antes, las variables rotas pasaban a NA solo en los meses de 2020 (etapas 1 y 2), y 2019
entraba como venía. Pero 2019 también trae meses con variables rotas: por ejemplo,
`mrentabilidad` vale 0 para todos los clientes en mayo y en octubre. Ese cero entraba al
entrenamiento como un dato real, y los lags y deltas de los dos meses siguientes lo
heredaban.

Ahora `herramientas/inicializar.py` trata a 2019 igual que el pipeline trata a 2020:

- **Cómo.** Arma la referencia de 2019 con los datos como vienen (igual que antes: la
  referencia no cambia, así que la validación de 2020 da lo mismo). Después pasa cada mes
  de 2019 por `validar._chequear_variables`, el mismo detector y los mismos umbrales
  (`validacion`, en `config.yaml`) que usa el pipeline con 2020, y pone en NA las variables
  que marca para neutralizar, antes de guardar el crudo y de calcular las features.
- **Dónde se ve.** En la salida de `inicializar.py` (`datos/inicializar.log`): por mes,
  cuántas variables neutralizó y un renglón por variable con el motivo. No va a la tabla
  `validacion` ni al reporte, que siguen siendo de los meses de 2020.
- **Para aplicarlo** hay que rehacer el estado inicial: `resetear.py --desde-cero` y volver
  a correr `inicializar.py`. Con un estado inicial ya armado, `inicializar` saltea la carga
  de 2019 y el crudo queda sin neutralizar.

Qué se espera que neutralice (medido aparte, con la misma regla, sobre una copia del dataset
de la competencia; **falta confirmarlo con el log de una corrida**):

| Mes | Variables que pasan de 0 a NA |
|---|---|
| 201904 | `ctarjeta_visa_debitos_automaticos`, `mttarjeta_visa_debitos_automaticos` |
| 201905 | `mrentabilidad`, `mrentabilidad_annual`, `mcomisiones`, `mactivos_margen`, `mpasivos_margen`, `ccomisiones_otras`, `mcomisiones_otras` |
| 201910 | las siete de mayo, más `ctarjeta_visa_descuentos`, `mtarjeta_visa_descuentos` y `chomebanking_transacciones` |

- De enero a junio el detector también marca `tmobile_app` y `cmobile_app_trx`, que en esos
  meses ya son todo NA: aparecen en el log, pero no cambia nada.
- En octubre hay cuatro variables en cero que **no** marca (`ccajeros_propios_descuentos`,
  `mcajeros_propios_descuentos`, `ctarjeta_master_descuentos`, `mtarjeta_master_descuentos`):
  en 2019 valen cero para más del 95% de los clientes (`vacia_en_2019`), y con esa regla
  tampoco se marcarían en 2020. Quedan como están.

Qué cambia después: las features de 2019 (la variable en el mes roto, y sus lags y deltas en
los dos meses siguientes) y, con ellas, todos los entrenamientos del calentamiento. Se mueven
los tests de sep-19 y oct-19 y los modelos que quedan vigentes para 2020, y puede cambiar el
campeón inicial. El margen del campeón (4%) se calibró con 2019: conviene revisar si se
mantiene con 2019 neutralizado.

## Cómo se corre

Instalación, una sola vez:

```bash
conda env create -f environment.yml
```

### Procedimiento

Todo en la terminal, desde la raíz del repo. Los comandos son de bash (Git Bash en
Windows); para PowerShell, ver la nota de los logs en el paso 4.

**Paso 0. Activar el entorno** (cada vez que se abre la terminal)

```bash
conda activate dmeyf-cp02
```

**Paso 1. Revisar `config.yaml`** (ver "Opciones en config.yaml", abajo).

**Paso 2. Preparar 2019 y el calentamiento** (una vez, o cuando cambien las features o
los modelos). Construye el estado inicial con 2019 y lo guarda como snapshot.

```bash
python -u herramientas/inicializar.py 2>&1 | tee datos/inicializar.log
```

- Tarda horas (A es la más lenta). La primera vez también baja el dataset (~700 MB).
- Al cargar 2019 neutraliza sus variables rotas y dice cuáles (ver "2019 también se
  neutraliza").
- Si se corta, se vuelve a correr: lo terminado se saltea. Al terminar deja
  `reportes/reporte_pipeline.html` desde sep-19, el mismo reporte que después completa
  cada mes del pipeline (para rehacerlo con lo que haya en el estado: `--solo-reporte`).

**Paso 3. Armar los archivos de 202001 a 202006** (una vez)

```bash
python herramientas/preparar_inputs.py
```

Deja `202001.csv` a `202006.csv` en `datos/inputs_prueba/`. Hay que procesarlos todos, en
orden, antes de la clase: la cátedra trae 202007 a 202009 y el pipeline espera que el
último mes procesado sea 202006. Para probar la validación con un archivo roto:

```bash
python herramientas/preparar_inputs.py --sabotear columna --mes 202003 --variable mpayroll
```

**Paso 4. Correr un mes** (se repite por cada mes, en orden)

```bash
cp datos/inputs_prueba/<yyyymm>.csv input/
python -u correr_pipeline.py 2>&1 | tee datos/pipeline_<yyyymm>.log
```

En clase, en lugar de `datos/inputs_prueba` va la carpeta donde dejes los archivos de la cátedra.

- `output/churn_<yyyymm>.csv`: la salida del mes.
- `reportes/reporte_pipeline.html`: el reporte acumulativo (se abre en el navegador).
- Al terminar, el csv del mes pasa a `input/procesados/`.

Logs en PowerShell 5.1: `tee` guarda el archivo en otra codificación y los acentos se ven
mal. En su lugar (la primera línea, una vez por terminal; igual para `inicializar.py`, con
`datos/inicializar.log`):

```powershell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
python -u correr_pipeline.py | Tee-Object -Variable salida
$salida | Out-File -Encoding utf8 datos/pipeline_<yyyymm>.log
```

**Paso 5. Volver a empezar** (sin repetir inicializar). `resetear` borra `estado/`,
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
  modelo_a.py         H2: 6 meses, congelado
  modelo_b.py         H3: 4 meses ponderados por recencia, reentrenable
  entrenados/         los modelos entrenados (.txt de LightGBM); no se suben a GitHub

exploracion/          pruebas del grupo, solo con datos 2019; lo que funciona pasa a pipeline/
ensayos/              ensayos archivados (archivar_ensayo.py); no se suben a GitHub

input/  output/  reportes/
estado/  estado_inicial/   el estado del pipeline y su snapshot; no se suben a GitHub
datos/                     el dataset completo de la cátedra y los inputs de prueba; no se sube
```

**Agregar un modelo:** copiar `modelos/modelo_a.py` como `modelo_c.py`, cambiar la receta
(las constantes del principio) y sumarlo en `config.yaml`. El pipeline no se toca.

**Estrategia de modelos:** A (H2) se entrena en `inicializar.py` y queda congelado:
reentrenarlo no entra en los 15 minutos. B (H3) es
barato y se reentrena todos los meses con los 4 meses con clase que terminan en M-2. Las
dos predicen todos los meses. Arranca como campeona la de mayor ganancia en el test de
oct-19 del calentamiento, y el campeón cambia si la retadora le gana en la curva de M-2
por más del margen de `config.yaml`.
