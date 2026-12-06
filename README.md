# dmeyf-cp02 · Pipeline Productivo de Churn

Segunda competencia de DMEyF 2026 (comisión de los lunes). En lugar de un submit,
construimos un pipeline que procesa los datos **mes a mes**, como si el modelo
estuviera en producción, y genera:

- `output/churn_<yyyymm>.csv`: los clientes a los que marketing tiene que enviar el estímulo
  (fase 2; en fase 1, un `churn_<yyyymm>_<estrategia>.csv` por estrategia).
- `reportes/`: un reporte acumulativo que muestra cómo evolucionan los modelos.

## Reglas de la consigna

- Estrategias y modelos definidos **solo con datos de 201901 a 201912**.
- Cada archivo mensual (`input/<yyyymm>.csv`) se procesa **una sola vez**.
- Al menos **dos modelos**, pero una sola recomendación por cliente.
- **15 minutos por mes**, desde que se copia el archivo hasta tener la salida y el reporte.
- Ensayo con 202001 a 202006. En clase, la cátedra trae 202007 a 202009 (con modificaciones).

## Qué pasa cuando llega un mes M

```
input/M.csv
 1. VALIDAR            mes esperado · columnas y tipos · variables rotas
 2. ACTUALIZAR         neutralizar variables rotas · features de M · clase definitiva de M-2
 3. EVALUAR Y DECIDIR  métricas de M-2 por modelo · campeón · reentrenar o no · corte
 4. PREDECIR           todos los modelos sobre M · output: el del campeón (fase 2) o uno por estrategia (fase 1)
 5. REPORTAR           reporte acumulativo a partir de la base de métricas
```

**La clase se calcula siempre para M-2.** Cuando llega M ya se sabe todo sobre M-2:
BAJA+2 si estaba en M-1 y no está en M; BAJA+1 si no estaba en M-1 ni está en M;
CONTINUA si está en M. Es definitiva: nunca se reescribe.

**Validación en tres niveles:**

| Nivel | Qué lo dispara | Qué hace |
|---|---|---|
| Stop | Mes duplicado o fuera de orden, archivo ilegible, falta `numero_de_cliente` | Frena sin tocar nada |
| Alerta | Variable rota, columna faltante, tipo incorrecto, caída fuerte de clientes | Pone NA, lo registra y sigue |
| Info | Drift moderado, columna nueva | Solo lo registra |

## Cómo se corre

Instalación, una sola vez:

```bash
conda env create -f environment.yml
```

### Receta

Todo en la terminal (Git Bash en Windows), desde la raíz del repo.

**Paso 0. Activar el entorno** (cada vez que se abre la terminal)

```bash
conda activate dmeyf-cp02
```

**Paso 1. Elegir qué correr en `config.yaml`** (ver "Opciones en config.yaml", abajo).

**Paso 2. Preparar 2019 y el calentamiento** (una vez, o cuando cambien las features o
los modelos). Construye el estado inicial con 2019 y lo guarda como snapshot.

```bash
python -u herramientas/inicializar.py 2>&1 | tee datos/inicializar.log
python herramientas/archivar_ensayo.py --init     # opcional: guarda este calentamiento
```

- **Tiempo:** A tarda ~2 h 20 min (4 entrenamientos de 23 a 46 min, con 8 hilos, en la
  máquina de Guille con 32 GB de RAM) y B ~15 min.
  La primera vez también baja el dataset (~700 MB) y lo convierte a parquet (una sola vez,
  unos minutos; de ahí en adelante se lee en segundos).
- **Memoria:** necesita todo 2019 junto para armar la referencia (~2,5 GB, con picos de ~5 GB).
- **Si se corta:** se vuelve a correr. Lo terminado se saltea (cada estrategia tiene una
  huella de su `.py` y de `features.py`); la estrategia que quedó a medias se rehace entera.
- **Ver los números:** al terminar, muestra los tests de sep-19 y oct-19 de cada estrategia
  contra los de los experimentos, y los envíos de nov-19 y dic-19, y deja
  `reportes/reporte_init.html`. Para rehacer solo el reporte (por ejemplo, después de
  `resetear`, que borra `reportes/`): `python herramientas/inicializar.py --solo-reporte`.
  Solo lee el estado.

**Paso 3. Armar los archivos de 202001 a 202006** (una vez)

```bash
python herramientas/preparar_inputs.py
```

Deja `202001.csv` a `202006.csv` en `datos/inputs_prueba/`. Hay que procesarlos todos, en
orden, antes de la clase: la cátedra trae 202007 a 202009 y el pipeline espera que el
último mes procesado sea 202006. Para probar la validación con archivos rotos, ver
"Archivos de prueba", abajo.

**Paso 4. Correr un mes** (se repite por cada mes, en orden)

```bash
cp datos/inputs_prueba/<yyyymm>.csv input/
python -u correr_pipeline.py 2>&1 | tee datos/pipeline_<yyyymm>.log
```

En clase, en lugar de `datos/inputs_prueba` va la carpeta donde dejes los archivos de la cátedra.

- `output/`: en fase 1, `churn_<yyyymm>_A.csv` y `churn_<yyyymm>_B.csv`; en fase 2,
  `churn_<yyyymm>.csv`.
- `reportes/reporte_pipeline.html`: el reporte acumulativo (se abre en el navegador).
- Al terminar, el csv del mes pasa a `input/procesados/`.

**Paso 5. Volver a empezar** (sin repetir inicializar)

Antes, guardar el ensayo (ver "Guardar un ensayo", abajo): `resetear` borra el estado, los
outputs y el reporte.

```bash
python herramientas/archivar_ensayo.py             # antes de resetear: guarda el ensayo
python herramientas/resetear.py                    # vuelve al final de inicializar
python herramientas/resetear.py --deshacer         # deshace solo el último mes
python herramientas/resetear.py --hasta <yyyymm>   # deshace hasta que el último sea ese mes
```

Solo se deshacen meses de 2020 en adelante (por ejemplo, volver a junio después de correr
julio a septiembre en clase). Deshacer un mes borra su output (deja de estar procesado).
Su csv queda en `input/procesados/`: para volver a correrlo, se copia de ahí a `input/`.

### Orden de las pruebas

Para probar el pipeline entero en una máquina, conviene este orden (de lo más rápido a
lo más largo):

1. **B sola.** Comentar A en `config.yaml` (con `#`), inicializar (~20 min) y correr
   202001 a 202006 (~4-5 min por mes). Sirve para ver que todo anda de punta a punta.
2. **Calentar A.** `resetear`, descomentar A e inicializar. B se saltea (por la huella)
   y solo se entrena A: tarda horas, conviene dejarlo de noche.
3. **A y B sin competir** (fase 1, `competir: false`). `resetear` y 202001 a 202006: sale
   un csv por estrategia y el reporte las compara.
4. **A y B compitiendo** (fase 2, `competir: true`). `resetear` y otra vez 202001 a
   202006: sale un solo csv, el del campeón. Es como se corre en clase.

Entre 3 y 4 no hace falta repetir inicializar: el calentamiento es el mismo en las dos
fases. Antes de cada `resetear`, guardar el ensayo con `archivar_ensayo.py` (abajo):
`resetear` borra `estado/`, `output/` y `reportes/`.

### Guardar un ensayo (antes de resetear)

**Siempre antes del `resetear`**: `resetear` borra `estado/`, `output/` y `reportes/`, y
lo que no se archivó se pierde. Al terminar cada ensayo:

```bash
python herramientas/archivar_ensayo.py --init     # después de una inicialización
python herramientas/archivar_ensayo.py            # después de correr el pipeline
python herramientas/archivar_ensayo.py --probar   # muestra qué haría, sin hacerlo
```

Crea `ensayos/<MMDD>_<nn>_E-<estrategias>_<fase>/` (fase: `fase1`, `fase2` o
`init`; nn: número del ensayo en el día) y cada archivo lleva ese nombre como prefijo, para
que se entienda solo si se manda a alguien. Copia los reportes y los outputs, mueve los
logs (`datos/inicializar.log`, `datos/pipeline_<yyyymm>.log`) y deja un `notas.md` para
completar. Un ensayo del pipeline lleva también el reporte del último ensayo `init` con las
mismas estrategias (otro, con `--desde <ensayo>`). Las estrategias y la fase salen de
`config.yaml`: archivar antes de cambiarlo.

El número `nn` sale de los ensayos de `ensayos/` de cada máquina: es para el control
propio de cada uno. Dos integrantes pueden tener un ensayo con el mismo nombre; si se
comparten o se juntan en un mismo lugar (un Drive, la VM), hay que tenerlo en cuenta, por
ejemplo agregando quién lo corrió al nombre de la carpeta.

```
ensayos/
├── 1205_01_E-AB_init/
│   ├── reporte/  1205_01_E-AB_init_reporte.html
│   ├── logs/     1205_01_E-AB_init.log
│   └── 1205_01_E-AB_init_notas.md
└── 1205_02_E-AB_fase1/
    ├── reporte/  1205_01_E-AB_init_reporte.html      (el calentamiento del que partió)
    │             1205_02_E-AB_fase1_reporte_pipeline.html
    ├── output/   1205_02_E-AB_fase1_churn_202001_A.csv …
    ├── logs/     1205_02_E-AB_fase1_pipeline_202001.log …
    └── 1205_02_E-AB_fase1_notas.md
```

Los logs se guardan con `tee`, que es de Git Bash. En PowerShell 5.1, `tee` guarda el
archivo en otra codificación y los acentos se ven mal; en su lugar (la primera línea, una
vez por terminal):

```powershell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
python -u correr_pipeline.py | Tee-Object -Variable salida
$salida | Out-File -Encoding utf8 datos/pipeline_<yyyymm>.log
```

Igual para `inicializar.py`, con `datos/inicializar.log`. Para guardar también el estado al final del
ensayo (permite rehacer el reporte después; ocupa bastante), copiar `estado/` a mano a la
carpeta del ensayo antes de resetear.

### Opciones en config.yaml

Las que se tocan seguido:

| Opción | Valores | Qué cambia | ¿Hay que repetir inicializar? |
|---|---|---|---|
| `campeon.competir` | `false` / `true` | Fase 1 (un csv por estrategia) o fase 2 (campeón, un csv) | No, alcanza con resetear |
| `modelos:` | comentar A o B con `#` | Qué estrategias corren | Sí, si se agrega una que no se calentó |

Las que se ajustan con el análisis de 2019 (provisorias):

| Opción | Hoy | Qué es |
|---|---|---|
| `campeon.margen` | `0.04` | Por cuánto tiene que ganar la retadora para pasar a campeona |
| `corte.ventana_vecinos` | `200` | El ±k del corte por vecinos |
| `alertas.caida_ambas` / `caida_meses` | `0.10` / `3` | Alerta "caen las dos" |
| `validacion: …` | varios | Umbrales de validación (STOP, alertas, drift) |

Las que no se tocan: `rutas`, `url_dataset`, `ganancia`, `meses.desarrollo` (es regla de
la consigna) y `limite_minutos`.

- Si se cambia `modelos:` o `competir` para una prueba, **no se commitea** sin acordarlo
  con el grupo.
- Todo cambio en el config vale para inicializar y para el pipeline a la vez: leen el
  mismo archivo.

### Si una corrida se cae

Cada corrida escribe primero en `estado/staging/<yyyymm>/`, y cada etapa terminada deja
una marca. La base oficial recién se actualiza al final (commit). Si algo falla, se
vuelve a correr `correr_pipeline.py` y retoma desde la etapa donde quedó; la base nunca
queda a medio escribir. Con `--desde <etapa>` se fuerza a repetir desde una etapa (por
ejemplo, después de corregir código), y con `--reiniciar-mes` se descarta lo hecho y el
mes empieza de cero.

### Archivos de prueba

Genera los archivos de ensayo 202001 a 202006 en `datos/inputs_prueba/` (una vez):

```bash
python herramientas/preparar_inputs.py
```

Para probar la validación con archivos rotos:

```bash
python herramientas/preparar_inputs.py --sabotear columna --mes 202003 --variable mpayroll
```

Deja el archivo en `datos/inputs_prueba/saboteados/columna/202003.csv`. Los otros
sabotajes son `ceros` (variable en cero) y `clientes` (saca una fracción con `--fraccion`).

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
  entrenados/         los modelos entrenados (.txt de LightGBM), no se suben a GitHub

exploracion/          pruebas del grupo, solo con datos 2019; lo que funciona pasa a pipeline/
ensayos/              ensayos archivados (archivar_ensayo.py); no se suben a GitHub

input/  output/  reportes/  estado/  estado_inicial/  datos/
```

`estado/`, `estado_inicial/` y `datos/` no se suben a GitHub. El dataset completo de la cátedra va en `datos/`.

**Agregar un modelo:** copiar `modelos/modelo_a.py` como `modelo_c.py`, cambiar la receta
(las constantes del principio) y sumarlo en `config.yaml`. El pipeline no se toca.

**Estrategia de modelos:** A (H2) se entrena en `inicializar.py` y queda congelado:
reentrenarlo tarda ~10 min por semilla y no entra en los 15 minutos. B (H3) es barato y se
reentrena todos los meses con los 4 meses con clase que terminan en M-2. Las dos predicen
todos los meses. En fase 2 arranca como campeona la de mayor ganancia en el test de oct-19
del calentamiento (lo muestra el reporte de `inicializar.py`), y el campeón cambia si la
retadora le gana en la curva de M-2 por más del margen de `config.yaml`.
