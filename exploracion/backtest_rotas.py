"""Backtest de 2019: ¿qué conviene hacer con una variable rota?

Mismo esquema que backtest_n.py (para cada mes M, entrenar hasta M-2 y predecir M), con el
modelo B. Con el mismo modelo se predice M varias veces: con los datos como son (control) y
con un grupo de variables roto (todo cero, como preparar_inputs.py --sabotear ceros) en M
o en M-1. El mes roto se trata de tres maneras:
- cero: queda como llega, sin neutralizar.
- na: lo que hace hoy el pipeline. Lo que marca el detector de validar.py pasa a NA.
- arrastre: lo que marca el detector toma el valor del mes anterior del mismo cliente (NA
  si el cliente no estaba o no tenía valor).
El tratamiento se aplica al crudo y las features se rehacen con features.calcular: los lags
y deltas heredan lo mismo que heredarían en el pipeline.

Escenarios, elegidos solo con 2019: cada una de las TOP variables más importantes del
modelo del primer test, sola; las TOP juntas; las 2*TOP juntas; las que se rompieron de
verdad en 201905; y AL_AZAR variables sorteadas.

Si el mes de test llegó roto de verdad (201910: en el estado esas variables ya están en
NA), se suma el escenario "rotura real de <mes>", solo en M y sin romper nada a mano: cero
es como llegaron, na es lo que hizo el pipeline (tiene que dar igual al control) y arrastre
es la alternativa. En ese mes, los demás escenarios se comparan contra un control que ya
trae la rotura real.

Por mes, escenario, lugar de la rotura y tratamiento guarda el AUC y la ganancia con el N
de M-2 (el corte por vecinos de la curva sin romper de M-2: lo que hubiera mandado el
pipeline). No mide el caso M-2, en que el mes roto ya entra al entrenamiento: eso pide
reentrenar por escenario. No escribe el estado del pipeline: solo lo lee.

Deja resultados_<mes>.csv, resumen.csv, escenarios.json (qué variables rompe cada
escenario) y las predicciones de cada caso en predicciones/, para volver a medir sin
correr de nuevo. El control de cada mes es la misma predicción que deja backtest_n.py para B.

Necesita el estado de 2019 de herramientas/inicializar.py (usa el crudo, las features, la
referencia y la clase: sus pasos 0 a 3).

Uso: python exploracion/backtest_rotas.py [salida] [--tests 201908 201909 201910] [--estado carpeta]
     (salida: default ~/corridas/backtest_rotas · --estado: otro estado que el del repo)
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from herramientas.funciones_comunes import (COL_CLASE, COL_CLIENTE, COL_MES, COL_PROB,
                                            armar_entrenamiento, auc, cargar_config, cargar_modelo,
                                            corte_por_vecinos, curva_ganancia, sumar_meses)
from pipeline import features
from pipeline.base_datos import BaseDatos
from pipeline.validar import _chequear_variables

ESTRATEGIA = 'B'
TESTS = [201908, 201909, 201910]   # sus ventanas de entrenamiento ya tienen los dos lags
TOP = 5                         # cuántas de las variables más importantes se rompen
AL_AZAR = 10                    # tamaño del grupo sorteado
SEMILLA = 100019
MES_ROTO_DE_VERDAD = 201905
TRATAMIENTOS = ['cero', 'na', 'arrastre']
LUGARES = {'M': 0, 'M-1': 1}    # la rotura llega en M o un mes antes


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('salida', nargs='?', default=str(Path.home() / 'corridas' / 'backtest_rotas'))
    parser.add_argument('--tests', type=int, nargs='+', default=TESTS, help='meses de test (yyyymm)')
    parser.add_argument('--estado', help='carpeta de otro estado; por defecto, el del repo')
    args = parser.parse_args()

    salida = Path(args.salida)
    (salida / 'predicciones').mkdir(parents=True, exist_ok=True)
    cfg = cargar_config()
    if args.estado:
        cfg['rutas']['estado'] = str(Path(args.estado).resolve())
    bd = BaseDatos(cfg)
    modelo = cargar_modelo(ESTRATEGIA)
    clases = bd.leer_tabla('clases')
    referencia, umbrales = bd.leer_referencia(), cfg['validacion']
    ventana = cfg['corte']['ventana_vecinos']

    for test in sorted(args.tests):
        archivo = salida / f'resultados_{test}.csv'
        if archivo.exists():
            print(f'{test}: ya está, se saltea', flush=True)
            continue
        print(f'{test}:', flush=True)
        # El N que hubiera mandado el pipeline: el de la curva sin romper de M-2
        n_m2 = _corte(control(bd, modelo, sumar_meses(test, -2), clases, salida), cfg, ventana)
        modelos = entrenar(bd, modelo, test)
        p_control = control(bd, modelo, test, clases, salida, modelos)
        n_control = _corte(p_control, cfg, ventana)
        escenarios = leer_o_elegir_escenarios(salida, modelos, bd, referencia['columnas'])

        # crudos[k]: el crudo de M-k. El control rehecho desde el crudo tiene que dar las
        # features del estado: si no, este script no arma las features como el pipeline
        crudos = {k: bd.leer_mes('crudo', sumar_meses(test, -k)) for k in (0, 1, 2)}
        rehechas = features.calcular(crudos[0], {1: crudos[1], 2: crudos[2]})
        assert _iguales(rehechas, bd.leer_mes('features', test)), \
            f'Las features de {test} rehechas desde el crudo no coinciden con las del estado'
        del rehechas

        # Si M llegó roto de verdad, en el estado esas variables ya están en NA (y el mes
        # anterior tenía datos). Con ellas se arma un escenario más, solo en M
        real = f'rotura real de {test}'
        propias = [v for v in referencia['columnas']
                   if crudos[0][v].isna().all() and not crudos[1][v].isna().all()]
        if propias:
            escenarios = {**escenarios, real: propias}
            (salida / f'rotura_real_{test}.json').write_text(json.dumps(propias, indent=2),
                                                             encoding='utf-8')

        filas = [{'mes': test, 'escenario': 'control', 'variables': 0, 'lugar': '',
                  'tratamiento': '', 'marcadas': 0, **medir(p_control, cfg, n_m2, n_control)}]
        for i, (nombre, rotas) in enumerate(escenarios.items(), 1):
            inicio = time.perf_counter()
            detectadas = set()
            for lugar, k in ({'M': 0} if nombre == real else LUGARES).items():
                for tratamiento in TRATAMIENTOS:
                    tratado, marcadas = tratar(crudos[k], crudos[k + 1], rotas, tratamiento,
                                               referencia, umbrales)
                    detectadas.update(marcadas)
                    partes = {**crudos, k: tratado}
                    f = features.calcular(partes[0], {1: partes[1], 2: partes[2]})
                    p = predecir(modelo, modelos, f, clases, test)
                    p.to_parquet(salida / 'predicciones' / f'{test}_e{i}_{lugar}_{tratamiento}.parquet',
                                 index=False)
                    if nombre == real and tratamiento == 'na':
                        # Volver a neutralizar lo que llegó roto tiene que devolver el control
                        igual = np.array_equal(p[COL_PROB].to_numpy(), p_control[COL_PROB].to_numpy())
                        print(f'  {real}: na igual al control: {"sí" if igual else "NO"}', flush=True)
                    filas.append({'mes': test, 'escenario': nombre, 'variables': len(rotas),
                                  'lugar': lugar, 'tratamiento': tratamiento,
                                  'marcadas': len(marcadas), **medir(p, cfg, n_m2, n_control)})
            print(f'  {nombre}: {len(rotas)} variables, el detector marca {len(detectadas)} · '
                  f'{(time.perf_counter() - inicio) / 60:.1f} min', flush=True)
        pd.DataFrame(filas).to_csv(archivo, index=False)

    resumen(salida, args.tests)


# ------------------------------------------------------------------ modelos y predicciones

def entrenar(bd, modelo, mes):
    """Los modelos que el pipeline usaría para predecir mes: entrenados hasta mes-2."""
    meses = modelo.meses_entrenamiento(sumar_meses(mes, -2))
    inicio = time.perf_counter()
    modelos = modelo.entrenar(armar_entrenamiento(bd, meses))
    print(f'  modelo de {mes}: train {meses[0]}-{meses[-1]} · '
          f'{(time.perf_counter() - inicio) / 60:.1f} min', flush=True)
    return modelos


def predecir(modelo, modelos, f, clases, mes):
    """numero_de_cliente, probabilidad y clase_ternaria de mes, con las features f."""
    p = pd.DataFrame({COL_CLIENTE: f[COL_CLIENTE].to_numpy(), COL_PROB: modelo.predecir(modelos, f)})
    return p.merge(clases.loc[clases[COL_MES] == mes, [COL_CLIENTE, COL_CLASE]], on=COL_CLIENTE)


def control(bd, modelo, mes, clases, salida, modelos=None):
    """Las predicciones de mes sin romper nada. Quedan en control_<mes>.parquet: si ya
    están, no vuelve a entrenar."""
    archivo = salida / f'control_{mes}.parquet'
    if archivo.exists():
        return pd.read_parquet(archivo)
    if modelos is None:
        modelos = entrenar(bd, modelo, mes)
    p = predecir(modelo, modelos, bd.leer_mes('features', mes), clases, mes)
    p.to_parquet(archivo, index=False)
    return p


def _corte(p, cfg, ventana):
    return corte_por_vecinos(curva_ganancia(p, cfg), ventana)[0]


def medir(p, cfg, n_m2, n_control):
    """AUC y ganancia (en millones) con el N de M-2, con el N del control del mismo mes y
    en el pico de la curva."""
    curva = curva_ganancia(p, cfg)
    en = lambda n: float(curva[min(n, len(curva)) - 1]) / 1e6
    return {'auc': auc(p), 'gan_n_m2': en(n_m2), 'gan_n_control': en(n_control),
            'gan_max': float(curva.max()) / 1e6}


def _iguales(a, b):
    return list(a.columns) == list(b.columns) and np.array_equal(
        a.to_numpy(dtype=np.float64), b.to_numpy(dtype=np.float64), equal_nan=True)


# ------------------------------------------------------------------ roturas

def leer_o_elegir_escenarios(salida, modelos, bd, variables):
    """{nombre: [variables que se rompen]}. Se eligen una vez, con los modelos del primer
    test, y quedan en escenarios.json para que todos los meses usen los mismos.

    Solo mira 2019: la importancia de cada variable (ganancia de sus cortes, sumada entre
    las semillas y entre la variable, sus lags y sus deltas) y el crudo de mayo.
    """
    archivo = salida / 'escenarios.json'
    if archivo.exists():
        return json.loads(archivo.read_text(encoding='utf-8'))
    importancia = dict.fromkeys(variables, 0.0)
    for m in modelos:
        for nombre, ganancia in zip(m.feature_name(), m.feature_importance('gain')):
            importancia[re.sub(r'_(lag|delta)_\d+$', '', nombre)] += ganancia
    orden = sorted(variables, key=lambda v: -importancia[v])

    # Rotas de verdad: todo NA en el crudo de mayo (ya neutralizado) y con datos en junio
    roto = bd.leer_mes('crudo', MES_ROTO_DE_VERDAD)
    sano = bd.leer_mes('crudo', sumar_meses(MES_ROTO_DE_VERDAD, 1))
    de_verdad = [v for v in variables if roto[v].isna().all() and not sano[v].isna().all()]
    azar = set(np.random.default_rng(SEMILLA).choice(variables, AL_AZAR, replace=False))

    escenarios = {f'top {i + 1}: {v}': [v] for i, v in enumerate(orden[:TOP])}
    escenarios[f'top 1 a {TOP} juntas'] = orden[:TOP]
    escenarios[f'top 1 a {2 * TOP} juntas'] = orden[:2 * TOP]
    escenarios[f'rotas de verdad en {MES_ROTO_DE_VERDAD}'] = de_verdad
    escenarios[f'{AL_AZAR} al azar'] = [v for v in variables if v in azar]
    archivo.write_text(json.dumps(escenarios, indent=2, ensure_ascii=False), encoding='utf-8')
    return escenarios


def tratar(crudo, anterior, rotas, tratamiento, referencia, umbrales):
    """El crudo de un mes con las variables `rotas` en cero para todos, y ya tratado.

    anterior es el crudo del mes previo (para arrastre). Devuelve (crudo, variables que
    marcó el detector). Lo que el detector no marca queda en cero, como en el pipeline.
    """
    tratado = crudo.copy()
    tratado[rotas] = 0.0
    if tratamiento == 'cero':
        return tratado, []
    # El detector del pipeline, mirando solo las variables que se rompieron
    hallazgos = []
    _chequear_variables(tratado, {'variables': {v: referencia['variables'][v] for v in rotas}},
                        umbrales, hallazgos)
    marcadas = [h['variable'] for h in hallazgos if h['neutralizar']]
    if marcadas and tratamiento == 'na':
        tratado[marcadas] = np.nan
    elif marcadas:
        tratado[marcadas] = (anterior.set_index(COL_CLIENTE)[marcadas]
                             .reindex(tratado[COL_CLIENTE]).to_numpy())
    return tratado, marcadas


# ------------------------------------------------------------------ resumen

def resumen(salida, tests):
    """Junta los resultados_<mes>.csv en resumen.csv y muestra cada tratamiento contra el
    control: ganancia con el N de M-2 (en millones) y AUC (por mil)."""
    archivos = [salida / f'resultados_{t}.csv' for t in sorted(tests)]
    r = pd.concat([pd.read_csv(a) for a in archivos if a.exists()], ignore_index=True)
    r.to_csv(salida / 'resumen.csv', index=False)
    sin_romper = r[r['escenario'] == 'control'].set_index('mes')
    d = r[r['escenario'] != 'control'].copy()
    d['d_gan'] = d['gan_n_m2'] - d['mes'].map(sin_romper['gan_n_m2'])
    d['d_auc'] = (d['auc'] - d['mes'].map(sin_romper['auc'])) * 1000
    orden = list(dict.fromkeys(d['escenario']))
    columnas = [(lugar, t) for lugar in LUGARES for t in TRATAMIENTOS]

    def tabla(datos, valor, funcion):
        # dropna: la rotura real solo existe en su mes y solo en M
        return (datos.pivot_table(index='escenario', columns=['lugar', 'tratamiento'],
                                  values=valor, aggfunc=funcion)
                .reindex(orden).dropna(how='all').reindex(columns=columnas))

    print('\n== Control: el mes como está en el estado, sin romper nada a mano ==')
    print(sin_romper[['auc', 'gan_n_m2', 'gan_n_control', 'gan_max']].round(4).to_string())
    for mes, datos in d.groupby('mes'):
        print(f'\n== {mes}: ganancia con el N de M-2 menos la del control, en millones ==')
        print(tabla(datos, 'd_gan', 'sum').round(1).to_string())
    print('\n== Los meses sumados: ganancia con el N de M-2 menos la del control, en millones ==')
    print(tabla(d, 'd_gan', 'sum').round(1).to_string())
    print('\n== Promedio de los meses: AUC menos la del control (por mil) ==')
    print(tabla(d, 'd_auc', 'mean').round(2).to_string())


if __name__ == '__main__':
    main()
