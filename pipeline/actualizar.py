"""Etapa 2. ACTUALIZAR el estado con el mes M.

1. Neutraliza (NA) las variables que la etapa 1 marcó como rotas. Va antes del FE para
   que los lags y deltas no hereden ceros falsos.
2. Calcula las features de M (ver features.py).
3. Calcula la clase definitiva de M-2, con la lógica de la cátedra:
   - BAJA+2: estaba en M-1 y no está en M
   - BAJA+1: no estaba en M-1 ni está en M
   - CONTINUA: está en M
   Nunca se reescribe: si la clase de M-2 ya está en la base, no se recalcula y queda un
   aviso en la tabla avisos.
4. Deja M (crudo y con features) y la clase de M-2 en staging.
"""
import numpy as np
import pandas as pd

from herramientas.funciones_comunes import (COL_CLIENTE, COL_MES, calcular_clase,
                                            sumar_meses)
from pipeline import features

ETAPA = 'actualizar'


def ejecutar(mes, bd, cfg):
    # 1. Neutralizar
    crudo = bd.leer_mes('recibido', mes, corrida=mes)
    validacion = bd.leer_tabla('validacion', corrida=mes)
    validacion = validacion[validacion['mes_corrida'] == mes]
    a_neutralizar = sorted(validacion.loc[validacion['neutralizar'], 'variable'].unique())
    crudo[a_neutralizar] = np.nan
    bd.escribir_mes('crudo', mes, crudo, corrida=mes)

    # 2. Features
    anteriores = {k: _crudo_si_existe(bd, sumar_meses(mes, -k)) for k in features.ORDENES}
    bd.escribir_mes('features', mes, features.calcular(crudo, anteriores), corrida=mes)

    # 3. Clase de M-2
    m2, m1 = sumar_meses(mes, -2), sumar_meses(mes, -1)
    clases = bd.leer_tabla('clases')
    if clases is not None and (clases[COL_MES] == m2).any():
        detalle_clase = f'la clase de {m2} ya estaba, no se recalcula'
        bd.escribir_tabla('avisos', pd.DataFrame([{'etapa': ETAPA, 'detalle': detalle_clase}]),
                          corrida=mes)
    elif bd.existe_mes('crudo', m2) and bd.existe_mes('crudo', m1):
        clase = calcular_clase(bd.leer_mes('crudo', m2, columnas=[COL_CLIENTE])[COL_CLIENTE],
                               bd.leer_mes('crudo', m1, columnas=[COL_CLIENTE])[COL_CLIENTE],
                               crudo[COL_CLIENTE])
        bd.escribir_tabla('clases', clase.assign(**{COL_MES: m2}), corrida=mes)
        cuenta = clase['clase_ternaria'].value_counts()
        detalle_clase = (f'clase de {m2}: {cuenta.get("BAJA+2", 0):,} BAJA+2, '
                         f'{cuenta.get("BAJA+1", 0):,} BAJA+1, {cuenta.get("CONTINUA", 0):,} CONTINUA')
    else:
        detalle_clase = f'sin crudo de {m2} o {m1}: no se puede calcular la clase de {m2}'

    bd.marcar_etapa(mes, ETAPA)
    print(f'Actualizar {mes}: {len(a_neutralizar)} variables neutralizadas · '
          f'features de {len(crudo):,} clientes · {detalle_clase}')


def _crudo_si_existe(bd, mes):
    return bd.leer_mes('crudo', mes) if bd.existe_mes('crudo', mes) else None
