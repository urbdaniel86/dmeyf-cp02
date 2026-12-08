"""Modelo A: H2c-US (el CAMPEON de los experimentos colaborativos).

LightGBM entrenado con los 6 meses con clase que terminan en M-2 (de M-7 a M-2), ponderados
por recencia (el mes k de 6 pesa k/6). Se reentrena todos los meses. Es un ensamble de 10
modelos: cada semilla usa su propia muestra del 10% de CONTINUA, y la predicción es el
promedio de las 10 probabilidades. La especificación y el porqué de cada decisión están en
MODELOS_PRODUCCION.md y REPORTE_incrementales.md, en el repo de experimentos colaborativos.

Para crear un modelo nuevo: copiar este archivo como modelo_c.py, cambiar la receta
(las constantes de abajo) y sumarlo en config.yaml. Cada modelo es autocontenido y tiene
la misma forma, así el pipeline los trata a todos igual:
- REENTRENABLE: si el pipeline lo puede reentrenar dentro de una corrida mensual.
- meses_entrenamiento: qué meses usa, a partir del último mes con clase.
- entrenar: recibe los datos ya cargados y devuelve los modelos (uno por semilla).
- predecir: recibe los modelos y un mes, devuelve la probabilidad por cliente.
El modelo no lee ni escribe archivos: guardar y cargar los .txt de LightGBM en
modelos/entrenados/ lo hace pipeline/base_datos.py.

Diferencia con los experimentos: las variables rotas las neutraliza el pipeline con su
detector (validar.py), no con la regla "0 o NULL para todos los clientes" del notebook.
Difieren en 4 variables de 201910, que en 2019 ya eran casi todas cero.
"""
import lightgbm as lgb
import numpy as np

from herramientas.funciones_comunes import sumar_meses

NOMBRE = 'H2c-US seis meses'
REENTRENABLE = True

# ----------------------------------------------------------------------------- receta
VENTANA_MESES = 6

# Positivas: BAJA+1, BAJA+2 y BAJA+3 (CONTINUA del mes m que en m+1 es BAJA+2). BAJA+3 pesa
# PESO_BAJA3 (lo eligió Optuna). La ganancia solo cobra BAJA+2
POSITIVAS_TRAIN = ('BAJA+1', 'BAJA+2', 'BAJA+3')
PESO_BAJA3 = 0.8158505151677845

# Undersampling: todas las positivas y esta fracción de CONTINUA, que pasa a pesar 1/fracción.
# Una muestra distinta por semilla: con una sola muestra para las 10, el ensamble pierde ~4M
FRACCION_CONTINUA = 0.1

# Nunca son features. foto_mes además porque con meses apilados el modelo cortaría por
# ella, y el mes a predecir es un valor que ningún árbol vio
COLS_PROHIBIDAS = {'numero_de_cliente', 'foto_mes', 'clase_ternaria'}

# La misma semilla para el sorteo de CONTINUA y para LightGBM
SEMILLAS = [100019 + i for i in range(10)]

# Hiperparámetros de Optuna (train 201901-201906, validación 201908). num_iterations fijo, sin
# early stopping. num_threads fijo: con otra cantidad de hilos los árboles pueden no salir
# idénticos. 16 son los núcleos físicos de la VM (32 vCPU): ahí fue lo más rápido
PARAMS = {
    'objective': 'binary', 'verbose': -1,
    'bagging_freq': 1, 'deterministic': True, 'force_row_wise': True, 'num_threads': 16,
    'num_leaves': 126,
    'learning_rate': 0.02520337259601186,
    'min_data_in_leaf': 376,
    'feature_fraction': 0.7581327907193326,
    'bagging_fraction': 0.9123127545801368,
    'num_iterations': 261,
}


def meses_entrenamiento(ultimo_mes_con_clase):
    """Los VENTANA_MESES meses que terminan en ultimo_mes_con_clase (M-2), de viejo a nuevo."""
    return [sumar_meses(ultimo_mes_con_clase, -k) for k in range(VENTANA_MESES - 1, -1, -1)]


def entrenar(df):
    """Entrena un modelo por semilla con df (features + foto_mes + clase_ternaria).

    df tiene que traer exactamente los meses de meses_entrenamiento(), todos con clase.
    Devuelve la lista de lgb.Booster.
    """
    assert df['clase_ternaria'].notna().all(), 'Hay filas sin clase en los datos de entrenamiento'

    # Orden fijo de filas: LightGBM depende de él (lección de la 01), y el sorteo de
    # CONTINUA también
    df = df.sort_values(['foto_mes', 'numero_de_cliente'], kind='stable').reset_index(drop=True)
    features = [c for c in df.columns if c not in COLS_PROHIBIDAS]
    X = df[features].to_numpy(dtype=np.float32)
    clase = _con_baja3(df)

    meses = sorted(df['foto_mes'].unique())
    recencia = df['foto_mes'].map({m: (i + 1) / len(meses) for i, m in enumerate(meses)})
    continua = clase == 'CONTINUA'
    pesos = (recencia.to_numpy() * np.where(continua, 1 / FRACCION_CONTINUA, 1)
             * np.where(clase == 'BAJA+3', PESO_BAJA3, 1))
    y = np.isin(clase, POSITIVAS_TRAIN).astype(np.int8)

    modelos = []
    for s in SEMILLAS:
        # El sorteo es sobre todas las filas de la ventana (ya ordenadas): las positivas se
        # quedan siempre, salga lo que salga
        queda = ~continua | (np.random.default_rng(s).random(len(df)) < FRACCION_CONTINUA)
        datos = lgb.Dataset(X[queda], y[queda], weight=pesos[queda], feature_name=features,
                            params={'feature_pre_filter': False})
        modelos.append(lgb.train({**PARAMS, 'seed': s}, datos))
    return modelos


def _con_baja3(df):
    """clase_ternaria con BAJA+3: la CONTINUA del mes m que en m+1 es BAJA+2. No se marca en el
    último mes de la ventana (M-2), porque su BAJA+3 depende de la clase de M-1, que todavía no
    está completa. df viene ordenado."""
    clase = df['clase_ternaria'].to_numpy(dtype=object).copy()
    meses = sorted(df['foto_mes'].unique())
    for m in meses[:-1]:
        b2_siguiente = df.loc[(df['foto_mes'] == sumar_meses(m, 1))
                              & (df['clase_ternaria'] == 'BAJA+2'), 'numero_de_cliente']
        marcar = ((df['foto_mes'] == m) & (df['clase_ternaria'] == 'CONTINUA')
                  & df['numero_de_cliente'].isin(b2_siguiente)).to_numpy()
        clase[marcar] = 'BAJA+3'
    return clase


def predecir(modelos, df):
    """Probabilidad de baja de cada fila de df: el promedio de los modelos de cada semilla.

    Toma las columnas por nombre, en el orden con que se entrenó. Si falta alguna (por
    ejemplo, porque la validación la descartó) entra como NA: LightGBM la trata como
    faltante en lugar de fallar.
    """
    features = modelos[0].feature_name()
    X = df.reindex(columns=features).to_numpy(dtype=np.float32)
    return np.mean([m.predict(X) for m in modelos], axis=0)
