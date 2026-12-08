"""Feature engineering de un mes. Acá colabora todo el grupo.

Recibe el mes M y los meses anteriores que necesite (lags, deltas, tendencias) y
devuelve las features de M. Solo puede usar información disponible hasta M.
Las ideas se prueban primero en exploracion/ y pasan acá cuando funcionan.

Hoy: los hiperparámetros de los modelos A y B (H2c-US y H9-US) se buscaron con estas mismas
features, en el repo de experimentos colaborativos. Si cambian, hay que volver a buscarlos.
- Para todas las variables: lag y delta de orden 1 y 2, con nombres <variable>_lag_<k> y
  <variable>_delta_<k> (delta = valor actual - lag).
- El lag de orden k exige que el cliente esté en todos los meses de M-1 a M-k: si faltó
  un mes, queda NA en lugar de traer un dato más viejo haciéndose pasar por el anterior.
- Orden de columnas: id y mes, las variables crudas, y por cada variable lag_1, delta_1,
  lag_2, delta_2. LightGBM depende del orden: si cambia, cambian los modelos.
"""
import numpy as np
import pandas as pd

from herramientas.funciones_comunes import COL_CLIENTE, COL_MES

ORDENES = (1, 2)


def calcular(actual, anteriores):
    """Features del mes.

    actual: crudo de M (numero_de_cliente, foto_mes y las variables).
    anteriores: {k: crudo de M-k o None si no existe}, para k en ORDENES.
    Devuelve actual con las features agregadas a la derecha.
    """
    variables = [c for c in actual.columns if c not in (COL_CLIENTE, COL_MES)]
    clientes = actual[COL_CLIENTE]
    valores = actual[variables].to_numpy(dtype=np.float64)

    # Clientes presentes en cada mes anterior, para la regla de meses consecutivos
    presentes = {k: (clientes.isin(df[COL_CLIENTE]).to_numpy() if df is not None
                     else np.zeros(len(actual), dtype=bool))
                 for k, df in anteriores.items()}

    lags = {}
    for k in ORDENES:
        previo = anteriores.get(k)
        if previo is None:
            lags[k] = np.full(valores.shape, np.nan)
            continue
        lag = (previo.set_index(COL_CLIENTE)[variables].reindex(clientes)
               .to_numpy(dtype=np.float64))
        continuo = np.logical_and.reduce([presentes[j] for j in range(1, k + 1)])
        lag[~continuo] = np.nan
        lags[k] = lag

    nombres, columnas = [], []
    for i, v in enumerate(variables):
        for k in ORDENES:
            nombres += [f'{v}_lag_{k}', f'{v}_delta_{k}']
            columnas += [lags[k][:, i], valores[:, i] - lags[k][:, i]]
    nuevas = pd.DataFrame(np.column_stack(columnas), columns=nombres, index=actual.index)
    return pd.concat([actual, nuevas], axis=1)
