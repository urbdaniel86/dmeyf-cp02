# dmeyf-cp02 · Pipeline productivo de churn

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

```bash
conda env create -f environment.yml
conda activate dmeyf-cp02
```

Una sola vez (o cuando cambien las features o los modelos): construye el estado inicial
con 2019 y lo guarda como snapshot.

```bash
python herramientas/inicializar.py
```

- **Tiempo:** A tarda ~3 h 20 min (4 entrenamientos de ~50 min con 16 hilos) y B ~15 min.
  Para un ensayo rápido, se saca A de `modelos:` en `config.yaml` y se calienta solo B.
- **Memoria:** necesita todo 2019 junto para armar la referencia (~2,5 GB, con picos de ~5 GB).
- **Si se corta:** se vuelve a correr. Lo terminado se saltea (cada estrategia tiene una
  huella de su `.py` y de `features.py`); la estrategia que quedó a medias se rehace entera.

Genera los archivos de ensayo 202001 a 202006 en `datos/inputs_prueba/`:

```bash
python herramientas/preparar_inputs.py
```

Por cada mes: copiar el archivo a `input/` y correr

```bash
python correr_pipeline.py
```

Para volver al estado inicial y empezar a probar de nuevo:

```bash
python herramientas/resetear.py
```

O para deshacer meses sin volver al principio (por ejemplo, volver a junio después de
correr julio a septiembre en clase):

```bash
python herramientas/resetear.py --deshacer        # deshace el último mes procesado
python herramientas/resetear.py --hasta 202006    # deshace hasta que el último sea 202006
```

Solo se deshacen meses de 2020 en adelante. Deshacer un mes borra su output (deja de estar
procesado). Su csv queda en `input/procesados/`: para volver a correrlo, se copia de ahí a
`input/`.

### Si una corrida se cae

Cada corrida escribe primero en `estado/staging/<yyyymm>/`, y cada etapa terminada deja
una marca. La base oficial recién se actualiza al final (commit). Si algo falla, se
vuelve a correr `correr_pipeline.py` y retoma desde la etapa donde quedó; la base nunca
queda a medio escribir. Con `--desde <etapa>` se fuerza a repetir desde una etapa (por
ejemplo, después de corregir código), y con `--reiniciar-mes` se descarta lo hecho y el
mes empieza de cero.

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
  modelo_a.py         H2: 6 meses, congelado (campeón inicial)
  modelo_b.py         H3: 4 meses ponderados por recencia, reentrenable (retador)
  entrenados/         los modelos entrenados (.txt de LightGBM), no se suben a GitHub

exploracion/          pruebas del grupo, solo con datos 2019; lo que funciona pasa a pipeline/

input/  output/  reportes/  estado/  estado_inicial/  datos/
```

`estado/`, `estado_inicial/` y `datos/` no se suben a GitHub. El dataset completo de la cátedra va en `datos/`.

**Agregar un modelo:** copiar `modelos/modelo_a.py` como `modelo_c.py`, cambiar la receta
(las constantes del principio) y sumarlo en `config.yaml`. El pipeline no se toca.

**Estrategia de modelos:** A (H2) se entrena en `inicializar.py` y queda congelado:
reentrenarlo tarda ~10 min por semilla y no entra en los 15 minutos. B (H3) es barato y se
reentrena todos los meses con los 4 meses con clase que terminan en M-2. Las dos predicen
todos los meses; el campeón cambia si la retadora le gana en la curva de M-2 por más del
margen de `config.yaml`.
