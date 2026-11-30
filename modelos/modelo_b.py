"""Modelo B: H3 de los experimentos colaborativos. Es el retador.

LightGBM entrenado con los 4 meses con clase que terminan en M-2, ponderados por
recencia: el mes k de 4 pesa k/4 (el más viejo 0.25, el último 1). Es barato de
reentrenar (~0.7 min por semilla con 16 hilos), así que es el modelo que el pipeline
puede reentrenar dentro de los 15 minutos por mes. Cuándo se reentrena y cuándo pasa a
ser campeón lo decide pipeline/evaluar.py, no este archivo.

Resultado en los experimentos (train 201905-201908, test 201910): AUC 0.9240 +- 0.0004
con 5 semillas, ganancia máxima 290,1 M estimulando a 4.011 clientes.

Misma forma que modelo_a.py (ver ahí).
"""
import lightgbm as lgb
import numpy as np

NOMBRE = 'H3 recencia'
REENTRENABLE = True

# ----------------------------------------------------------------------------- receta
VENTANA_MESES = 4
RECENCIA = True             # peso lineal creciente hacia el último mes de la ventana

# Se entrena con BAJA+1 y BAJA+2 juntas (más positivos, aprende mejor el patrón de
# "se está yendo"), aunque la ganancia solo cobra BAJA+2
POSITIVAS_TRAIN = ('BAJA+1', 'BAJA+2')

# Nunca son features. foto_mes además porque con meses apilados el modelo cortaría por
# ella, y el mes a predecir es un valor que ningún árbol vio
COLS_PROHIBIDAS = {'numero_de_cliente', 'foto_mes', 'clase_ternaria'}

SEMILLA = 100019
SEMILLAS = 5                # se promedia la probabilidad de las 5

# Hiperparámetros de Optuna en el experimento H3 (con 201903-201906 ponderados, validando
# en 201908). num_iterations es la que eligió el early stopping. num_threads fijo: con otra
# cantidad de hilos los árboles pueden no salir idénticos; 8 es lo que tiene la VM
PARAMS = {
    'objective': 'binary', 'metric': 'auc', 'verbose': -1,
    'bagging_freq': 1, 'deterministic': True, 'force_row_wise': True, 'num_threads': 8,
    'num_leaves': 50,
    'learning_rate': 0.04131862573110087,
    'min_data_in_leaf': 3991,
    'feature_fraction': 0.5642371220843259,
    'bagging_fraction': 0.8707072164990015,
    'num_iterations': 140,
}


def sumar_meses(yyyymm, k):
    total = (yyyymm // 100) * 12 + yyyymm % 100 - 1 + k
    return (total // 12) * 100 + total % 12 + 1


def meses_entrenamiento(ultimo_mes_con_clase):
    """Los VENTANA_MESES meses que terminan en ultimo_mes_con_clase (M-2), de viejo a nuevo."""
    return [sumar_meses(ultimo_mes_con_clase, -k) for k in range(VENTANA_MESES - 1, -1, -1)]


def entrenar(df):
    """Entrena un modelo por semilla con df (features + foto_mes + clase_ternaria).

    df tiene que traer exactamente los meses de meses_entrenamiento(), todos con clase.
    Devuelve la lista de lgb.Booster.
    """
    assert df['clase_ternaria'].notna().all(), 'Hay filas sin clase en los datos de entrenamiento'

    # Orden fijo de filas: LightGBM depende de él (lección de la 01)
    df = df.sort_values(['foto_mes', 'numero_de_cliente'], kind='stable')
    features = [c for c in df.columns if c not in COLS_PROHIBIDAS]
    X = df[features].to_numpy(dtype=np.float32)
    y = df['clase_ternaria'].isin(POSITIVAS_TRAIN).to_numpy(dtype=np.int8)

    pesos = None
    if RECENCIA:
        meses = sorted(df['foto_mes'].unique())
        peso_de_mes = {m: (i + 1) / len(meses) for i, m in enumerate(meses)}
        pesos = df['foto_mes'].map(peso_de_mes).to_numpy(dtype=np.float32)

    # El binning se arma con la primera semilla, como en los experimentos: LightGBM
    # muestrea filas con esa semilla para armar los bins
    datos = lgb.Dataset(X, y, weight=pesos, feature_name=features, free_raw_data=False,
                        params={**PARAMS, 'seed': SEMILLA})
    return [lgb.train({**PARAMS, 'seed': SEMILLA + i}, datos) for i in range(SEMILLAS)]


def predecir(modelos, df):
    """Probabilidad de baja de cada fila de df: el promedio de los modelos de cada semilla.

    Toma las columnas por nombre, en el orden con que se entrenó. Si falta alguna (por
    ejemplo, porque la validación la descartó) entra como NA: LightGBM la trata como
    faltante en lugar de fallar.
    """
    features = modelos[0].feature_name()
    X = df.reindex(columns=features).to_numpy(dtype=np.float32)
    return np.mean([m.predict(X) for m in modelos], axis=0)
