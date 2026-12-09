"""Backtest de 2019: ¿y si una variable llega distorsionada, sin quedar constante?

Sigue a backtest_rotas.py y necesita su salida: usa el mismo modelo (B), los mismos tests,
cuatro de sus grupos de variables (escenarios.json) y el mismo N (el de la curva sin tocar
de M-2). Allá la variable llegaba toda en cero y el detector la marcaba como rota. Acá
llega cambiada pero no constante: el detector a lo sumo la anota como drift y el pipeline
no la neutraliza.

Distorsiones, sobre el crudo de un solo mes (M o M-1) y para las variables del grupo:
- x1000 y div1000: otra escala.
- mitad_cero: en cero para la mitad de los clientes, sorteada.
- mezclada: cada cliente recibe los valores de otro (la misma mezcla para todo el grupo).
  La distribución de cada variable no cambia: mirándolas de a una no se nota.

Con el mismo modelo se predice M:
- con el mes distorsionado tal como llega, que es lo que haría hoy el pipeline: una
  predicción por distorsión;
- con las variables del grupo en NA (na) o con el valor del mes anterior del mismo cliente
  (arrastre): lo que daría tratarlas si se supiera cuáles son. Se trata a todo el grupo, lo
  marque o no el detector, y no depende de la distorsión: el valor que llegó se descarta.
Las features se rehacen con features.calcular: lags y deltas heredan lo mismo que
heredarían en el pipeline.

De cada variable distorsionada guarda qué dice el detector de validar.py (rota, o drift con
su PSI y su nivel), y lo mismo del mes sin tocar.

Falsa alarma: con el mes sin tocar, el detector ya anota algunas variables como drift
ALERTA. Se predice M con esas en NA y con arrastre: es lo que costaría, en un mes sano,
una regla que neutralizara todo lo que está en drift ALERTA.

Por mes, grupo, lugar y caso guarda el AUC y la ganancia con el N de M-2, como
backtest_rotas.py. Tampoco mide el caso M-2, en que el mes distorsionado entra al
entrenamiento. No escribe el estado del pipeline: solo lo lee.

Deja resultados_<mes>.csv, detector_<mes>.csv, resumen.csv, control_<mes>.parquet y las
predicciones de cada caso en predicciones/.

Uso: python exploracion/backtest_distorsion.py [salida] [--tests 201908 201909 201910] [--rotas carpeta]
     (salida: default ~/corridas/backtest_distorsion · --rotas: la salida de
      backtest_rotas.py, default ~/corridas/backtest_rotas)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from exploracion.backtest_rotas import _corte, _iguales, control, entrenar, medir, predecir
from herramientas.funciones_comunes import COL_CLIENTE, COL_PROB, cargar_config, cargar_modelo, sumar_meses
from pipeline import features
from pipeline.base_datos import BaseDatos
from pipeline.validar import _chequear_variables

ESTRATEGIA = 'B'
TESTS = [201908, 201909, 201910]
# Los grupos de escenarios.json que se distorsionan, por cómo empieza su nombre
GRUPOS = ('top 1:', 'top 1 a 5 juntas', 'top 1 a 10 juntas', '10 al azar')
DISTORSIONES = ['x1000', 'div1000', 'mitad_cero', 'mezclada']
TRATOS = ['na', 'arrastre']
LUGARES = {'M': 0, 'M-1': 1}    # la distorsión llega en M o un mes antes
SEMILLA = 100019
EN_ALERTA = 'ya en drift ALERTA, sin tocar'
TODAS = 'todas las variables'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('salida', nargs='?', default=str(Path.home() / 'corridas' / 'backtest_distorsion'))
    parser.add_argument('--tests', type=int, nargs='+', default=TESTS, help='meses de test (yyyymm)')
    parser.add_argument('--rotas', default=str(Path.home() / 'corridas' / 'backtest_rotas'),
                        help='carpeta con la salida de backtest_rotas.py')
    args = parser.parse_args()

    salida, rotas = Path(args.salida), Path(args.rotas)
    assert (rotas / 'escenarios.json').exists(), f'Falta {rotas / "escenarios.json"}: antes va backtest_rotas.py'
    escenarios = json.loads((rotas / 'escenarios.json').read_text(encoding='utf-8'))
    grupos = {nombre: variables for nombre, variables in escenarios.items() if nombre.startswith(GRUPOS)}
    assert len(grupos) == len(GRUPOS), f'En escenarios.json no están los grupos esperados: {list(escenarios)}'
    (salida / 'predicciones').mkdir(parents=True, exist_ok=True)
    cfg = cargar_config()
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
        # El mismo N que en backtest_rotas.py: el de su curva sin tocar de M-2 (si ese control
        # no está en su carpeta, se arma y queda en la salida de este script)
        m2 = sumar_meses(test, -2)
        carpeta = rotas if (rotas / f'control_{m2}.parquet').exists() else salida
        n_m2 = _corte(control(bd, modelo, m2, clases, carpeta), cfg, ventana)
        modelos = entrenar(bd, modelo, test)
        p_control = predecir(modelo, modelos, bd.leer_mes('features', test), clases, test)
        p_control.to_parquet(salida / f'control_{test}.parquet', index=False)
        comparar_control(p_control, rotas / f'control_{test}.parquet')
        n_control = _corte(p_control, cfg, ventana)

        # crudos[k]: el crudo de M-k. Rehecho desde el crudo, el control tiene que dar las
        # features del estado: si no, este script no arma las features como el pipeline
        crudos = {k: bd.leer_mes('crudo', sumar_meses(test, -k)) for k in (0, 1, 2)}
        rehechas = features.calcular(crudos[0], {1: crudos[1], 2: crudos[2]})
        assert _iguales(rehechas, bd.leer_mes('features', test)), \
            f'Las features de {test} rehechas desde el crudo no coinciden con las del estado'
        del rehechas

        def medir_caso(partes, nombre, grupo, variables, lugar, caso):
            """Predice M con los crudos de `partes`, guarda la predicción y devuelve su fila."""
            f = features.calcular(partes[0], {1: partes[1], 2: partes[2]})
            p = predecir(modelo, modelos, f, clases, test)
            p.to_parquet(salida / 'predicciones' / f'{test}_{nombre}_{lugar}_{caso}.parquet', index=False)
            return {'mes': test, 'grupo': grupo, 'variables': len(variables), 'lugar': lugar,
                    'caso': caso, **medir(p, cfg, n_m2, n_control)}

        filas = [{'mes': test, 'grupo': 'control', 'variables': 0, 'lugar': '', 'caso': 'control',
                  **medir(p_control, cfg, n_m2, n_control)}]
        detector = []
        for i, (grupo, variables) in enumerate(grupos.items(), 1):
            inicio = time.perf_counter()
            for lugar, k in LUGARES.items():
                mes_tocado = sumar_meses(test, -k)
                lecturas = {'sin tocar': leer_detector(crudos[k], variables, referencia, umbrales)}
                for caso in DISTORSIONES + TRATOS:
                    if caso in DISTORSIONES:
                        cambiado = distorsionar(crudos[k], variables, caso, mes_tocado)
                        lecturas[caso] = leer_detector(cambiado, variables, referencia, umbrales)
                    else:
                        cambiado = tratar(crudos[k], crudos[k + 1], variables, caso)
                    filas.append(medir_caso({**crudos, k: cambiado}, f'g{i}', grupo, variables, lugar, caso))
                for caso, lectura in lecturas.items():
                    detector += filas_detector(test, grupo, lugar, mes_tocado, caso, variables, lectura)
            print(f'  {grupo}: {len(variables)} variables · {(time.perf_counter() - inicio) / 60:.1f} min',
                  flush=True)

        # Falsa alarma: lo que el detector ya anota como drift ALERTA con el mes sin tocar
        todas = referencia['columnas']
        lectura = leer_detector(crudos[0], todas, referencia, umbrales)
        detector += filas_detector(test, TODAS, 'M', test, 'sin tocar', todas, lectura)
        en_alerta = [v for v in todas if lectura[v][:2] == ('drift', 'ALERTA')]
        print(f'  sin tocar, de {len(todas)} variables: {len(en_alerta)} en drift ALERTA', flush=True)
        for caso in TRATOS if en_alerta else []:
            cambiado = tratar(crudos[0], crudos[1], en_alerta, caso)
            filas.append(medir_caso({**crudos, 0: cambiado}, 'alerta', EN_ALERTA, en_alerta, 'M', caso))

        pd.DataFrame(detector).to_csv(salida / f'detector_{test}.csv', index=False)
        pd.DataFrame(filas).to_csv(archivo, index=False)

    resumen(salida, args.tests)


def comparar_control(p_control, anterior):
    """Dice si el control salió igual al de backtest_rotas.py: si es así, las dos pruebas
    se pueden comparar número contra número."""
    if not anterior.exists():
        return
    nuevo, viejo = p_control[COL_PROB].to_numpy(), pd.read_parquet(anterior)[COL_PROB].to_numpy()
    if np.array_equal(nuevo, viejo):
        print('  control igual al de backtest_rotas.py: sí', flush=True)
    elif len(nuevo) == len(viejo):
        print(f'  control igual al de backtest_rotas.py: NO (diferencia máxima {np.abs(nuevo - viejo).max():.2e})',
              flush=True)
    else:
        print('  control igual al de backtest_rotas.py: NO (otra cantidad de clientes)', flush=True)


# ------------------------------------------------------------------ distorsiones y tratos

def distorsionar(crudo, variables, distorsion, mes):
    """El crudo de un mes con `variables` distorsionadas.

    El sorteo sale del mes: un mes distorsionado es el mismo como M de un test y como M-1
    del siguiente, y la mitad (o la mezcla) es la misma para todos los grupos.
    """
    d = crudo.copy()
    g = np.random.default_rng(SEMILLA + mes)
    if distorsion == 'x1000':
        d[variables] = d[variables] * 1000
    elif distorsion == 'div1000':
        d[variables] = d[variables] / 1000
    elif distorsion == 'mitad_cero':
        d.loc[g.random(len(d)) < 0.5, variables] = 0.0
    elif distorsion == 'mezclada':
        d[variables] = d[variables].to_numpy()[g.permutation(len(d))]
    else:
        raise ValueError(f'Distorsión desconocida: {distorsion}')
    return d


def tratar(crudo, anterior, variables, trato):
    """Lo que daría tratar `variables`: NA, o el valor del mes anterior del mismo cliente
    (NA si no estaba o no tenía valor)."""
    t = crudo.copy()
    if trato == 'na':
        t[variables] = np.nan
    else:
        t[variables] = anterior.set_index(COL_CLIENTE)[variables].reindex(t[COL_CLIENTE]).to_numpy()
    return t


# ------------------------------------------------------------------ detector

def leer_detector(df, variables, referencia, umbrales):
    """{variable: (chequeo, nivel, valor)} según el detector del pipeline: ('rota', 'ALERTA',
    fracción de NA o el valor constante) o ('drift', nivel, PSI).

    Para tener el PSI de todas se lo llama con psi_info en 0. El nivel es el que daría con
    los umbrales de config.yaml: 'ALERTA', 'INFO' o '' (no avisa).
    """
    hallazgos = []
    _chequear_variables(df, {'variables': {v: referencia['variables'][v] for v in variables}},
                        {**umbrales, 'psi_info': 0.0}, hallazgos)
    return {h['variable']: (h['chequeo'],
                            h['nivel'] if h['chequeo'] != 'drift' or h['valor'] >= umbrales['psi_info'] else '',
                            h['valor'])
            for h in hallazgos}


def filas_detector(test, grupo, lugar, mes_tocado, caso, variables, lectura):
    return [{'mes': test, 'grupo': grupo, 'lugar': lugar, 'mes_tocado': mes_tocado, 'caso': caso,
             'variable': v, 'chequeo': lectura[v][0], 'nivel': lectura[v][1], 'valor': lectura[v][2]}
            for v in variables]


# ------------------------------------------------------------------ resumen

def resumen(salida, tests):
    """Junta los resultados_<mes>.csv en resumen.csv y muestra cada caso contra el control:
    ganancia con el N de M-2 (en millones), AUC (por mil) y qué dijo el detector."""
    r = pd.concat([pd.read_csv(a) for t in sorted(tests)
                   if (a := salida / f'resultados_{t}.csv').exists()], ignore_index=True)
    r.to_csv(salida / 'resumen.csv', index=False)
    sin_tocar = r[r['caso'] == 'control'].set_index('mes')
    d = r[r['caso'] != 'control'].copy()
    d['d_gan'] = d['gan_n_m2'] - d['mes'].map(sin_tocar['gan_n_m2'])
    d['d_auc'] = (d['auc'] - d['mes'].map(sin_tocar['auc'])) * 1000
    orden = list(dict.fromkeys(d['grupo']))

    def tabla(datos, valor, funcion):
        # dropna: la falsa alarma solo existe en M
        return (datos.pivot_table(index='grupo', columns='caso', values=valor, aggfunc=funcion)
                .reindex(orden).dropna(how='all').reindex(columns=DISTORSIONES + TRATOS))

    print('\n== Control: el mes como está en el estado ==')
    print(sin_tocar[['auc', 'gan_n_m2', 'gan_n_control', 'gan_max']].round(4).to_string())
    for lugar in LUGARES:
        datos = d[d['lugar'] == lugar]
        print(f'\n== Distorsión en {lugar}, los meses sumados: ganancia con el N de M-2 menos la del '
              f'control, en millones ==')
        print(tabla(datos, 'd_gan', 'sum').round(1).to_string())
        print(f'\n== Distorsión en {lugar}, promedio de los meses: AUC menos la del control (por mil) ==')
        print(tabla(datos, 'd_auc', 'mean').round(2).to_string())

    # El detector mira el mes distorsionado, que es el mismo como M de un test y como M-1
    # del siguiente: cada mes cuenta una vez
    det = pd.concat([pd.read_csv(a) for t in sorted(tests)
                     if (a := salida / f'detector_{t}.csv').exists()], ignore_index=True)
    det = det[det['grupo'] != TODAS].drop_duplicates(['mes_tocado', 'grupo', 'caso', 'variable'])
    det['rota'] = det['chequeo'] == 'rota'
    det['alerta'] = (det['chequeo'] == 'drift') & (det['nivel'] == 'ALERTA')
    det['info'] = (det['chequeo'] == 'drift') & (det['nivel'] == 'INFO')
    por_mes = det.groupby(['grupo', 'caso', 'mes_tocado'])[['rota', 'alerta', 'info']].sum()
    por_mes['total'] = por_mes.sum(axis=1)
    peor = por_mes.sort_values('total', kind='stable').groupby(level=['grupo', 'caso']).tail(1).reset_index()
    peor['texto'] = (peor['rota'].astype(str) + ' · ' + peor['alerta'].astype(str) + ' · '
                     + peor['info'].astype(str))
    print('\n== Detector: variables del grupo marcadas como rota · drift ALERTA · drift INFO '
          '(el mes con más marcas) ==')
    print(peor.pivot(index='grupo', columns='caso', values='texto')
          .reindex([g for g in orden if g != EN_ALERTA]).reindex(columns=['sin tocar'] + DISTORSIONES)
          .to_string())


if __name__ == '__main__':
    main()
