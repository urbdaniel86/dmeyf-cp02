"""Etapa 4. PREDECIR el mes M.

Corre todos los modelos sobre M y guarda la probabilidad de todos los clientes de cada
modelo (sirve para evaluarlos dentro de dos meses). Arma el output:
- fase 2 (config: campeon.competir = true): output/churn_<yyyymm>.csv, el del campeón.
- fase 1 (competir = false): output/churn_<yyyymm>_<estrategia>.csv, uno por estrategia.
Cada csv: numero_de_cliente, probabilidad, enviar (1 a los top N del corte de esa
estrategia). Quedan en staging y el commit los publica en output/ recién cuando el mes
terminó.
Registra métricas sin clase de M: distribución de probabilidades y cantidad de envíos.

No entrena: usa los modelos vigentes de cada estrategia (si evaluar.py reentrenó B en esta
corrida, los nuevos, que están en staging).
- predicciones/<M>.parquet (staging): numero_de_cliente, estrategia, probabilidad. Todas las
  estrategias, todos los clientes.
- cada csv de output: todos los clientes, ordenados por la probabilidad de su estrategia
  (de mayor a menor; ante empates, por cliente), con enviar = 1 a los top N de decisiones.
- tabla resumen_predicciones: por estrategia, percentiles de la probabilidad y envíos.
"""
import numpy as np
import pandas as pd

from herramientas.funciones_comunes import COL_CLIENTE, COL_PROB, FrenoDePipeline, cargar_modelo

ETAPA = 'predecir'


def ejecutar(mes, bd, cfg):
    features = bd.leer_mes('features', mes, corrida=mes)
    decisiones = bd.leer_tabla('decisiones', corrida=mes)
    decisiones = decisiones[decisiones['mes'] == mes] if decisiones is not None else None
    if decisiones is None or decisiones.empty:
        raise FrenoDePipeline(f'No hay decisiones de corte para {mes}: falta correr evaluar')
    envios = dict(zip(decisiones['estrategia'], decisiones['n_envios'].astype(int)))

    partes, resumen = [], []
    for e in cfg['modelos']:
        modelos = bd.leer_modelos(e, corrida=mes)
        probabilidad = cargar_modelo(e).predecir(modelos, features)
        partes.append(pd.DataFrame({COL_CLIENTE: features[COL_CLIENTE].to_numpy(),
                                    'estrategia': e, COL_PROB: probabilidad}))
        n = envios[e]
        p = np.percentile(probabilidad, [50, 90, 99])
        resumen.append({'estrategia': e, 'clientes': len(probabilidad), 'envios': min(n, len(probabilidad)),
                        'prob_media': float(probabilidad.mean()), 'prob_p50': p[0],
                        'prob_p90': p[1], 'prob_p99': p[2]})
    predicciones = pd.concat(partes, ignore_index=True)
    bd.escribir_mes('predicciones', mes, predicciones, corrida=mes)
    bd.escribir_tabla('resumen_predicciones', pd.DataFrame(resumen), corrida=mes)

    # Qué csv salen según la fase
    if cfg['campeon']['competir']:
        # Fase 2: un solo csv, el del campeón
        campeon = decisiones.loc[decisiones['campeon'].astype(bool), 'estrategia']
        if len(campeon) != 1:
            raise FrenoDePipeline(f'Las decisiones de {mes} tienen {len(campeon)} campeones: tiene que haber uno')
        listas = [(f'churn_{mes}.csv', campeon.iloc[0])]
    else:
        # Fase 1: uno por estrategia, cada una con su probabilidad y su N
        listas = [(f'churn_{mes}_{e}.csv', e) for e in cfg['modelos']]

    for nombre, e in listas:
        salida = armar_salida(predicciones[predicciones['estrategia'] == e], envios[e])
        bd.escribir_salida(mes, 'output', nombre, salida.to_csv(index=False, lineterminator='\n'))
        print(f'    {nombre} ({e}): enviar = 1 a {int(salida["enviar"].sum()):,} de '
              f'{len(salida):,} clientes', flush=True)
    print('    se publica en output/ con el commit', flush=True)

    bd.marcar_etapa(mes, ETAPA)


def armar_salida(predicciones, n):
    """Todos los clientes ordenados por probabilidad, con enviar = 1 a los top n."""
    salida = (predicciones[[COL_CLIENTE, COL_PROB]]
              .sort_values([COL_PROB, COL_CLIENTE], ascending=[False, True], kind='stable')
              .reset_index(drop=True))
    salida['enviar'] = (salida.index < n).astype(int)
    return salida
