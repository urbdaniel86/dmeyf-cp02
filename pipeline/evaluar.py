"""Etapa 3. EVALUAR M-2 Y DECIDIR.

1. Compara las predicciones que cada estrategia emitió para M-2 con la clase real de M-2:
   curva de ganancia, AUC, corte N y ganancia en ese N. Se saltea si todavía no hay
   predicciones de M-2.
2. Campeón, solo en fase 2 (config: campeon.competir = true): R1 + margen. La retadora
   pasa a campeona si su ganancia en su N supera a la del campeón en su N por más del
   margen (config: campeon.margen). En fase 1 (competir = false) no hay campeón: cada
   estrategia sigue su camino y predecir.py saca un csv por cada una.
3. Reentrena las estrategias reentrenables (hoy B) todos los meses, con los meses con
   clase que terminan en M-2. Los modelos nuevos quedan en staging.
4. Define el corte de cada estrategia como cantidad de envíos (top N), a partir de su
   curva de M-2: el N donde es máximo el promedio de la curva en ±ventana envíos
   (config: corte.ventana_vecinos).
Guarda métricas, decisiones y modelos nuevos en staging.

Fase 1 y fase 2 son dos maneras de correr el pipeline entero, no momentos de una
corrida (config: campeon.competir). En el calentamiento de inicializar.py (nov-19 y
dic-19) nunca hay campeón. En fase 2, si no hay campeón anterior, arranca el campeón
inicial: la estrategia de mayor ganancia en el último test del calentamiento (oct-19),
con campeon_inicial (funciones_comunes).

Lo que lee:
- predicciones/<M-2>.parquet: numero_de_cliente, estrategia, probabilidad (lo escribe
  predecir.py, o inicializar.py para nov-19 y dic-19).
- tabla clases (la de M-2 la acaba de calcular actualizar.py) y tabla decisiones.
Lo que escribe en staging:
- tabla metricas: una fila por estrategia con las métricas de M-2 (columna mes = M-2).
- tabla decisiones: una fila por estrategia con el corte para mandar en M (columna mes = M),
  si es la campeona, y de dónde salió el corte. predecir.py la lee.
- tabla reentrenos: estrategia, meses con que se entrenó, segundos.
- modelos reentrenados (bd.guardar_modelos con corrida).
- avisos: falta de predicciones o de clase, y la alerta "caen las dos".
"""
import time

import pandas as pd

from herramientas.funciones_comunes import (COL_CLASE, COL_CLIENTE, COL_MES, FrenoDePipeline,
                                            agregar_avisos, armar_entrenamiento, campeon_inicial,
                                            cargar_modelo, medir_predicciones, sumar_meses)

ETAPA = 'evaluar'


def ejecutar(mes, bd, cfg):
    m2 = sumar_meses(mes, -2)
    estrategias = list(cfg['modelos'])
    avisos = []
    decisiones_previas = bd.leer_tabla('decisiones')

    # 1. Métricas de M-2
    metricas = _medir_m2(m2, estrategias, bd, mes, cfg, decisiones_previas, avisos)
    bd.escribir_tabla('metricas', metricas, corrida=mes)
    print(f'    curvas de {m2}:', flush=True)
    for _, r in metricas.iterrows():
        print(f'      {r["estrategia"]}: AUC {r["auc"]:.4f} · N {r["n"]:,} · ganancia en N '
              f'{r["ganancia_n"] / 1e6:,.1f} M (pico {r["ganancia_max"] / 1e6:,.1f} M en {r["n_max"]:,})',
              flush=True)

    # 2. Campeón: solo en fase 2. En fase 1 no compiten y ninguna es campeona
    if cfg['campeon']['competir']:
        anterior = _campeon_anterior(decisiones_previas, bd.leer_tabla('metricas'), estrategias)
        campeon, motivo = elegir_campeon(anterior, metricas, estrategias, cfg['campeon']['margen'])
    else:
        campeon, motivo = None, 'fase 1: no compiten'

    # 3. Reentreno de las reentrenables
    reentrenos = []
    for e in estrategias:
        modelo = cargar_modelo(e)
        if not modelo.REENTRENABLE:
            continue
        meses = modelo.meses_entrenamiento(m2)
        print(f'    {e}: reentrenando con {meses[0]}-{meses[-1]}...', flush=True)
        inicio = time.perf_counter()
        bd.guardar_modelos(e, modelo.entrenar(armar_entrenamiento(bd, meses, corrida=mes)), corrida=mes)
        reentrenos.append({'estrategia': e, 'meses': f'{meses[0]}-{meses[-1]}',
                           'segundos': round(time.perf_counter() - inicio, 1)})
        print(f'      {reentrenos[-1]["segundos"]:.0f} s', flush=True)
    bd.escribir_tabla('reentrenos', pd.DataFrame(reentrenos, columns=['estrategia', 'meses', 'segundos']),
                      corrida=mes)

    # 4. Corte de cada estrategia para mandar en M
    decisiones = pd.DataFrame([{'mes': mes, 'estrategia': e, 'campeon': e == campeon,
                                **_corte(e, m2, metricas, decisiones_previas)}
                               for e in estrategias])
    bd.escribir_tabla('decisiones', decisiones, corrida=mes)

    avisos += _alerta_caen_todas(metricas, bd.leer_tabla('metricas'), cfg)
    agregar_avisos(bd, mes, ETAPA, avisos)
    bd.marcar_etapa(mes, ETAPA)

    print(f'    campeón: {campeon or "ninguno"} ({motivo}) · envíos: '
          + ', '.join(f'{d.estrategia} {d.n_envios:,}' for d in decisiones.itertuples()), flush=True)
    for a in avisos:
        print(f'    AVISO: {a}', flush=True)


def _medir_m2(m2, estrategias, bd, mes, cfg, decisiones_previas, avisos):
    columnas = ['mes', 'estrategia', 'auc', 'n', 'ganancia_n', 'n_max', 'ganancia_max',
                'n_usado', 'ganancia_usada']
    clases = bd.leer_tabla('clases', corrida=mes)
    clase = (clases.loc[clases[COL_MES] == m2, [COL_CLIENTE, COL_CLASE]]
             if clases is not None else pd.DataFrame())
    if clase.empty:
        avisos.append(f'No hay clase de {m2}: no se evalúa ninguna estrategia')
        return pd.DataFrame(columns=columnas)
    if not bd.existe_mes('predicciones', m2, corrida=mes):
        avisos.append(f'No hay predicciones de {m2}: no se evalúa ninguna estrategia')
        return pd.DataFrame(columns=columnas)

    predicciones = bd.leer_mes('predicciones', m2, corrida=mes)
    filas = []
    for e in estrategias:
        p = predicciones[predicciones['estrategia'] == e]
        if p.empty:
            avisos.append(f'{e} no tiene predicciones de {m2}: no se evalúa')
            continue
        df = p.merge(clase, on=COL_CLIENTE, how='inner')
        n_usado = _n_de(decisiones_previas, m2, e)
        filas.append({'mes': m2, 'estrategia': e, **medir_predicciones(df, cfg, n_usado)})
    return pd.DataFrame(filas, columns=columnas)


def _n_de(decisiones, mes, estrategia):
    """El corte con que la estrategia mandó ese mes, o None si no hay."""
    if decisiones is None:
        return None
    fila = decisiones[(decisiones['mes'] == mes) & (decisiones['estrategia'] == estrategia)]
    return int(fila['n_envios'].iloc[-1]) if len(fila) else None


def _campeon_anterior(decisiones, metricas, estrategias):
    """El campeón de la última corrida; si nunca hubo, el campeón inicial: el de mayor
    ganancia en el último test del calentamiento."""
    if decisiones is not None and 'campeon' in decisiones and decisiones['campeon'].fillna(False).astype(bool).any():
        decisiones = decisiones.assign(campeon=decisiones['campeon'].fillna(False).astype(bool))
        con_campeon = decisiones[decisiones['campeon']]
        return con_campeon.loc[con_campeon['mes'].idxmax(), 'estrategia']
    inicial, _ = campeon_inicial(metricas, estrategias)
    if inicial is None:
        raise FrenoDePipeline('No hay métricas del calentamiento para elegir el campeón inicial: '
                              'falta correr herramientas/inicializar.py')
    return inicial


def elegir_campeon(anterior, metricas, estrategias, margen):
    """R1 + margen. Devuelve (campeón, motivo).

    La mejor retadora pasa a campeona si su ganancia en su N supera a la del campeón en su
    N por más del margen. Sin métricas del campeón o de las retadoras, sigue el anterior.
    """
    ganancia = dict(zip(metricas['estrategia'], metricas['ganancia_n']))
    if anterior not in estrategias:
        # El campeón anterior se desactivó en config.yaml: pasa la mejor de las activas
        if not ganancia:
            return estrategias[0], f'{anterior} ya no está activa y no hay métricas'
        mejor = max(ganancia, key=ganancia.get)
        return mejor, f'{anterior} ya no está activa: pasa la de mayor ganancia'
    if anterior not in ganancia:
        return anterior, 'sin métricas del campeón: sigue'
    retadoras = {e: g for e, g in ganancia.items() if e != anterior}
    if not retadoras:
        return anterior, 'sin retadoras con métricas: sigue'
    mejor = max(retadoras, key=retadoras.get)
    umbral = ganancia[anterior] + margen * abs(ganancia[anterior])
    diferencia = retadoras[mejor] / ganancia[anterior] - 1 if ganancia[anterior] else float('inf')
    if retadoras[mejor] > umbral:
        return mejor, f'{mejor} superó a {anterior} por {diferencia:+.1%} (margen {margen:.0%})'
    return anterior, f'mejor retadora {mejor} a {diferencia:+.1%} (margen {margen:.0%}): sigue'


def _corte(estrategia, m2, metricas, decisiones_previas):
    """El N para mandar en M: el de la curva de M-2. Si no hay curva, el último N que usó
    la estrategia. Si no hubo ninguno, frena: falta el calentamiento."""
    fila = metricas[metricas['estrategia'] == estrategia]
    if len(fila):
        return {'n_envios': int(fila['n'].iloc[0]), 'origen': f'curva de {m2}'}
    if decisiones_previas is not None:
        previas = decisiones_previas[decisiones_previas['estrategia'] == estrategia]
        if len(previas):
            ultima = previas.loc[previas['mes'].idxmax()]
            return {'n_envios': int(ultima['n_envios']), 'origen': f'sin curva: el de {ultima["mes"]}'}
    raise FrenoDePipeline(f'{estrategia} no tiene curva de {m2} ni un corte anterior: '
                          'falta su calentamiento (herramientas/inicializar.py)')


def _alerta_caen_todas(metricas, historia, cfg):
    """Alerta si todas las estrategias quedan más de caida_ambas abajo del promedio de su
    ganancia en las últimas caida_meses curvas. Eso no se arregla cambiando de campeón."""
    caida, meses = cfg['alertas']['caida_ambas'], cfg['alertas']['caida_meses']
    if metricas.empty or historia is None:
        return []
    caidas = {}
    for r in metricas.itertuples():
        previas = (historia[(historia['estrategia'] == r.estrategia) & (historia['mes'] < r.mes)]
                   .drop_duplicates('mes', keep='last').sort_values('mes').tail(meses))
        if len(previas) < meses:
            return []   # todavía no hay historia suficiente
        promedio = previas['ganancia_n'].mean()
        caidas[r.estrategia] = 1 - r.ganancia_n / promedio if promedio > 0 else 0
    if all(c > caida for c in caidas.values()):
        detalle = ', '.join(f'{e} {c:.0%}' for e, c in caidas.items())
        return [f'Caen todas las estrategias contra su promedio de las últimas {meses} curvas '
                f'({detalle}): cambiar de campeón no lo arregla']
    return []
