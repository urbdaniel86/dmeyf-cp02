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
`README.md` completo antes de trabajar: ahí están la consigna, el flujo, la estructura y
cómo se corre. Lo que no está ahí está en el docstring de cada archivo.

La regla que más cuesta: estrategias y modelos se definen **solo con datos de 201901 a
201912**. Usar 2020 para decidir algo (features, umbrales, hiperparámetros) es hacer
trampa, aunque el dataset completo lo tenga. Los meses 2020 solo entran como archivos de
`input/`, de a uno, y cada uno se procesa una sola vez.

## Arquitectura: lo que no se rompe

`python correr_pipeline.py` corre cinco etapas en orden, una por archivo en `pipeline/`:
**validar → actualizar → evaluar → predecir → reportar**. Cada una tiene
`ejecutar(mes, bd, cfg)` (validar recibe el archivo) y termina con `bd.marcar_etapa`.

No cambies estas reglas sin que el grupo lo decida:

1. **`pipeline/base_datos.py` es el único que lee y escribe el estado** (`estado/`,
   `estado_inicial/`, `modelos/entrenados/`). Si necesitás algo que no ofrece, **proponé**
   agregarlo y esperá el OK; no leas el parquet por tu cuenta. Su docstring explica cómo
   se usa.
2. **Checkpoint con staging y commit.** Las etapas siempre pasan `corrida=mes`: escriben en
   `estado/staging/<yyyymm>/` y la base oficial se actualiza recién en el commit. Solo las
   herramientas escriben directo en la base (`corrida=None`).
3. **Los valores ajustables van en `config.yaml`**; la lógica, en el código. Nada de
   números mágicos ni rutas escritas a mano.
4. **La clase se calcula solo para M-2 y es definitiva** (`calcular_clase`, con la regla de
   la cátedra): nunca se reescribe. Si la etapa 2 encuentra una que ya existe, registra un
   aviso.
5. **Las variables rotas se neutralizan (NA) antes del feature engineering**, para que lags
   y deltas no hereden ceros falsos. Una variable rota nunca justifica perder el mes.
6. **El corte es una cantidad de envíos (top N)**, no un umbral de probabilidad.
7. **Validación en tres niveles** (Stop, Alerta, Info): ver el README.
8. **Un archivo por modelo en `modelos/`**, todos con la misma forma (ver `modelo_a.py`).
   Son autocontenidos a propósito: un modelo nuevo es una copia con otra receta más una
   entrada en `config.yaml`, y el pipeline no se toca. No leen ni escriben archivos.
   Cuándo se reentrena y quién es campeón lo decide `pipeline/evaluar.py`.
9. **`herramientas/`** prepara y opera el entorno; no es parte del pipeline.
10. **Toda función que se use en más de un script va en `herramientas/funciones_comunes.py`**
    y se importa desde ahí; nunca se copia. Antes de escribir una, fijate si ya está.

Vocabulario del grupo: la etapa 4 se llama **predecir** (no "scorear") y sus resultados son
**predicciones** (no "scores").

**Qué deja cada etapa en el estado** (`inicializar.py` deja lo mismo para nov-19 y dic-19):

- `predicciones/<mes>.parquet`: `numero_de_cliente`, `estrategia`, `probabilidad`; todas
  las estrategias, todos los clientes.
- `decisiones`: por estrategia y mes a mandar: `mes`, `estrategia`, `n_envios`, `campeon`
  (False en el calentamiento) y `origen`.
- `metricas`: por estrategia y mes con clase, las columnas de `medir_predicciones`.
- `reentrenos`, `avisos`, `resumen_predicciones`, `validacion`, `clases`, `tiempos` y
  `configs`.

Las tablas de `inicializar.py` quedan con `mes_corrida` 0: por eso `metricas` y
`decisiones` llevan su propia columna `mes`.

## Decisiones del grupo

- **Siempre compiten.** Todas las estrategias predicen y se guardan todos los meses; sale un
  solo `output/churn_<yyyymm>.csv`, el del campeón.
- **Campeón: R1 + margen.** Cada mes se mira la curva de M-2, cada estrategia en su propio
  N: la retadora pasa si supera al campeón por más del margen (4%, calibrado con 2019). Arranca
  la de mayor ganancia en el test de oct-19 del calentamiento.
- **Corte.** N es el máximo de la curva de ganancia de M-2 promediada con sus vecinos (±k).
- **Reentreno.** B, todos los meses, con los 4 meses con clase que terminan en M-2. A,
  congelada.
- **Calentamiento** (`inicializar.py`). Por estrategia: tests de sep-19 y oct-19, y
  predicciones de nov-19 y dic-19 con el N de su test.

## Cómo trabaja el grupo con git

- **Una rama por integrante**: `daniel`, `guille`, `Tomas`.
- **Al empezar cada sesión**: `git switch <rama>` y `git pull origin main`.
- **Nunca** commitees ni pushees a `main`: todo entra por pull request con la aprobación de
  otro integrante. Un PR por pieza terminada, chico; merge común (no squash) y la rama no se
  borra.
- **Nunca** uses `git push --force`, `git reset --hard` sobre trabajo ya pusheado ni
  comandos que reescriban historia. **No mergees PRs**: eso lo hacen los humanos.
- Commits chicos, con mensajes en castellano que digan qué hace el cambio.
- Al repo no suben datos, `estado/`, `estado_inicial/`, modelos entrenados ni outputs: mirá
  `git status` antes de commitear.

## Reglas para vos, Claude

- **Tocá solo lo que te pidieron.** Si hay que cambiar una interfaz compartida
  (`base_datos.py`, la forma de los modelos, las claves de `config.yaml`) o la estructura de
  carpetas, **pará y preguntá**. No inventes firmas: proponelas para que las acuerde el
  grupo.
- Si el docstring de un archivo dice qué hace, respetalo; si te parece que está mal,
  decíselo a tu humano.
- No crees archivos ni carpetas en la raíz sin preguntar. Las pruebas libres van en
  `exploracion/`.
- No agregues dependencias. LightGBM se instala solo desde `environment.yml` (conda-forge):
  otras versiones dan otros resultados.
- **Reproducibilidad:** ordená las filas al cargar datos (duckdb no garantiza el orden y
  LightGBM depende de él), fijá `num_threads` y semillas.
- **No lances corridas largas** sin el OK explícito de tu humano.
- Comentarios, docstrings y mensajes en castellano, con el estilo de los archivos que ya
  existen.
- El pipeline corre en una VM spot de Google Cloud (se puede apagar): lo que no esté en el
  estado o en GitHub se puede perder.
