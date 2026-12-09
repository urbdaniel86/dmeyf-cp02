"""Backtest de 2019: ¿y si el pipeline neutralizara también lo que queda en drift ALERTA?

Sigue a backtest_distorsion.py y necesita su salida y la de backtest_rotas.py. Aquella
prueba midió qué cuesta una variable que llega distorsionada sin quedar constante, y qué
daría neutralizarla sabiendo cuál es. Acá no se sabe cuál es: se aplica una regla que el
pipeline podría tener, con su detector y sus umbrales (validar._chequear_variables y
config.yaml).

La regla: toda variable que en el mes que llega queda en drift ALERTA (PSI >= psi_alerta)
pasa a NA antes de las features, igual que hoy las rotas. Las rotas se siguen
neutralizando. Lo que el detector no marca queda como llegó.

Se mide en dos mundos, con el mismo modelo (B), los mismos tests, los mismos grupos de
variables y el mismo N (el de la curva sin tocar de M-2) que las otras dos pruebas:
- encendida: la regla empieza a actuar en el mes en que llega la distorsión. El estado
  anterior y el modelo son los de hoy. Es sumar la regla sin volver a inicializar.
- desde_2019: la regla actuó sobre todos los meses desde 201901 (los de entrenamiento,
  M-2, M-1 y M) y el modelo se entrena con ese estado. Es sumar la regla y volver a
  correr inicializar.py.

En cada mundo se predice M:
- sana: sin distorsionar nada. La diferencia con el control de hoy es lo que cuesta la
  regla en un mes sano: lo que neutraliza ahí son falsas alarmas.
- con cada grupo distorsionado en M o en M-1 (x1000, div1000, mitad_cero, mezclada; los
  mismos sorteos que backtest_distorsion.py). El detector mira el mes distorsionado
  entero y la regla neutraliza lo que marca, sea del grupo o no.
Las features se rehacen con features.calcular: lags y deltas heredan lo mismo que
heredarían en el pipeline.

Para comparar, backtest_distorsion.py ya dejó los mismos casos con el pipeline de hoy (la
distorsión queda como llega) y con el grupo entero en NA (lo que daría saber cuáles son).

Tampoco mide el caso M-2, en que el mes distorsionado entra al entrenamiento. No escribe
el estado del pipeline: solo lo lee.

Deja resultados_<mes>_<mundo>.csv, resumen.csv, lecturas_meses.csv (lo que el detector
dice de cada mes del estado), control_<mes>.parquet y las predicciones de cada caso en
predicciones/.

Uso: python exploracion/backtest_regla_alerta.py [salida] [--tests 201908 201909 201910]
         [--mundos encendida desde_2019] [--psi-alerta 0.25] [--rotas carpeta] [--distorsion carpeta]
     (salida: default ~/corridas/backtest_regla_alerta · --rotas y --distorsion: las salidas
      de backtest_rotas.py y backtest_distorsion.py, default en ~/corridas · --psi-alerta:
      otro umbral para la regla que el de config.yaml)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from exploracion.backtest_distorsion import (DISTORSIONES, GRUPOS, LUGARES, TESTS, comparar_control,
                                             distorsionar, leer_detector)
from exploracion.backtest_rotas import _corte, _iguales, control, entrenar, medir, predecir
from herramientas.funciones_comunes import armar_entrenamiento, cargar_config, cargar_modelo, sumar_meses
from pipeline import features
from pipeline.base_datos import BaseDatos

ESTRATEGIA = 'B'
MUNDOS = ['encendida', 'desde_2019']
CLAVE = {'encendida': 'enc', 'desde_2019': 'd19'}    # para los nombres de las predicciones
SANA = 'sana'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('salida', nargs='?', default=str(Path.home() / 'corridas' / 'backtest_regla_alerta'))
    parser.add_argument('--tests', type=int, nargs='+', default=TESTS, help='meses de test (yyyymm)')
    parser.add_argument('--mundos', nargs='+', default=MUNDOS, choices=MUNDOS)
    parser.add_argument('--psi-alerta', type=float,
                        help='otro umbral de PSI para la regla; por defecto, psi_alerta de config.yaml')
    parser.add_argument('--rotas', default=str(Path.home() / 'corridas' / 'backtest_rotas'),
                        help='carpeta con la salida de backtest_rotas.py')
    parser.add_argument('--distorsion', default=str(Path.home() / 'corridas' / 'backtest_distorsion'),
                        help='carpeta con la salida de backtest_distorsion.py (para comparar en el resumen)')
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
    referencia, umbrales = bd.leer_referencia(), dict(cfg['validacion'])
    if args.psi_alerta is not None:
        umbrales['psi_alerta'] = args.psi_alerta
    print(f'regla: NA a lo que queda en drift ALERTA (PSI >= {umbrales["psi_alerta"]:g})', flush=True)
    ventana = cfg['corte']['ventana_vecinos']
    meses = Meses(bd, referencia, umbrales)

    for mundo in args.mundos:
        for test in sorted(args.tests):
            archivo = salida / f'resultados_{test}_{mundo}.csv'
            if archivo.exists():
                print(f'{mundo} · {test}: ya está, se saltea', flush=True)
                continue
            print(f'{mundo} · {test}:', flush=True)
            # El mismo N que en las otras dos pruebas: el de la curva sin tocar de M-2
            m2 = sumar_meses(test, -2)
            carpeta = rotas if (rotas / f'control_{m2}.parquet').exists() else salida
            n_m2 = _corte(control(bd, modelo, m2, clases, carpeta), cfg, ventana)

            # Rehecho desde el crudo, el mes sin tocar tiene que dar las features del estado:
            # si no, este script no arma las features como el pipeline
            assert _iguales(rehacer(meses.crudo, test), bd.leer_mes('features', test)), \
                f'Las features de {test} rehechas desde el crudo no coinciden con las del estado'

            if mundo == 'encendida':
                modelos = entrenar(bd, modelo, test)
                p_control = predecir(modelo, modelos, bd.leer_mes('features', test), clases, test)
                p_control.to_parquet(salida / f'control_{test}.parquet', index=False)
                comparar_control(p_control, rotas / f'control_{test}.parquet')
            else:
                modelos = entrenar_con_regla(bd, modelo, test, meses)
                carpeta = next((c for c in (salida, rotas) if (c / f'control_{test}.parquet').exists()), salida)
                p_control = control(bd, modelo, test, clases, carpeta)
            n_control = _corte(p_control, cfg, ventana)

            def medir_caso(partes, nombre, grupo, variables, lugar, caso, lectura):
                """Predice M con los crudos de `partes`, guarda la predicción y devuelve su fila.
                lectura: lo que el detector dijo del mes en que actuó la regla."""
                p = predecir(modelo, modelos, features.calcular(partes[0], {1: partes[1], 2: partes[2]}),
                             clases, test)
                p.to_parquet(salida / 'predicciones' / f'{test}_{CLAVE[mundo]}_{nombre}_{lugar}_{caso}.parquet',
                             index=False)
                en_alerta = [v for v in marcadas(lectura) if lectura[v][0] == 'drift']
                return {'mes': test, 'mundo': mundo, 'grupo': grupo, 'variables': len(variables),
                        'lugar': lugar, 'caso': caso, 'neutralizadas': len(en_alerta),
                        'del_grupo': len(set(en_alerta) & set(variables)), **medir(p, cfg, n_m2, n_control)}

            filas = [{'mes': test, 'mundo': 'hoy', 'grupo': 'control', 'variables': 0, 'lugar': '',
                      'caso': 'control', 'neutralizadas': 0, 'del_grupo': 0,
                      **medir(p_control, cfg, n_m2, n_control)}]

            # Mes sano. En encendida, la regla actúa desde M o desde M-1; en desde_2019, siempre
            for lugar, k in (LUGARES if mundo == 'encendida' else {'siempre': 0}).items():
                filas.append(medir_caso(partes_sanas(meses, mundo, test, k), SANA, SANA, [], lugar, SANA,
                                        meses.lectura(test)))
            print(f'  sana: la regla neutraliza {filas[-1]["neutralizadas"]} variables de {test} que no '
                  f'están rotas', flush=True)

            for i, (grupo, variables) in enumerate(grupos.items(), 1):
                inicio = time.perf_counter()
                del_grupo = {}
                for lugar, k in LUGARES.items():
                    mes_tocado = sumar_meses(test, -k)
                    for caso in DISTORSIONES:
                        # El detector mira cada variable por separado: del grupo, lo que dice
                        # ahora; del resto del mes, lo mismo que sin tocar
                        cambiado = distorsionar(meses.crudo(mes_tocado), variables, caso, mes_tocado)
                        lectura = {**meses.lectura(mes_tocado),
                                   **leer_detector(cambiado, variables, referencia, umbrales)}
                        partes = partes_sanas(meses, mundo, test, k)
                        partes[k] = aplicar_regla(cambiado, lectura)
                        filas.append(medir_caso(partes, f'g{i}', grupo, variables, lugar, caso, lectura))
                        if lugar == 'M':
                            del_grupo[caso] = filas[-1]['del_grupo']
                print(f'  {grupo}: {len(variables)} variables · la regla neutraliza del grupo '
                      + ', '.join(f'{c} {n}' for c, n in del_grupo.items())
                      + f' · {(time.perf_counter() - inicio) / 60:.1f} min', flush=True)

            pd.DataFrame(filas).to_csv(archivo, index=False)
            meses.guardar_lecturas(salida / 'lecturas_meses.csv')

    resumen(salida, Path(args.distorsion))


# ------------------------------------------------------------------ la regla

def marcadas(lectura):
    """Las variables que la regla pasa a NA: las rotas, como hoy, y las que quedan en drift
    ALERTA. lectura es {variable: (chequeo, nivel, valor)}, de leer_detector."""
    return [v for v, (_, nivel, _) in lectura.items() if nivel == 'ALERTA']


def aplicar_regla(crudo, lectura):
    """El crudo de un mes como lo dejaría la regla."""
    c = crudo.copy()
    a_na = marcadas(lectura)
    if a_na:
        c[a_na] = np.nan
    return c


class Meses:
    """Cada mes del estado: su crudo, lo que el detector dice de él (de todas las variables)
    y cómo quedaría con la regla. Guarda lo que ya leyó."""

    def __init__(self, bd, referencia, umbrales):
        self.bd, self.referencia, self.umbrales = bd, referencia, umbrales
        self._crudo, self._lectura, self._regla = {}, {}, {}
        self.comprobados = set()    # meses cuyas features rehechas ya se compararon con las del estado

    def crudo(self, mes):
        if mes not in self._crudo:
            self._crudo[mes] = self.bd.leer_mes('crudo', mes)
        return self._crudo[mes]

    def lectura(self, mes):
        if mes not in self._lectura:
            self._lectura[mes] = leer_detector(self.crudo(mes), self.referencia['columnas'],
                                               self.referencia, self.umbrales)
        return self._lectura[mes]

    def con_regla(self, mes):
        if mes not in self._regla:
            self._regla[mes] = aplicar_regla(self.crudo(mes), self.lectura(mes))
        return self._regla[mes]

    def guardar_lecturas(self, archivo):
        filas = [{'mes': mes, 'variable': v, 'chequeo': chequeo, 'nivel': nivel, 'valor': valor}
                 for mes, lectura in sorted(self._lectura.items())
                 for v, (chequeo, nivel, valor) in lectura.items()]
        pd.DataFrame(filas).to_csv(archivo, index=False)


def rehacer(crudo_de, mes):
    """Las features de mes, rehechas desde los crudos que da crudo_de(mes)."""
    return features.calcular(crudo_de(mes), {k: crudo_de(sumar_meses(mes, -k)) for k in features.ORDENES})


def partes_sanas(meses, mundo, test, k):
    """Los crudos de M, M-1 y M-2 sin distorsionar nada ({0: M, 1: M-1, 2: M-2}).

    desde_2019: los tres con la regla. encendida: con la regla desde M-k (el mes en que
    llega la distorsión) en adelante; los anteriores, como están hoy en el estado.
    """
    con_regla = (lambda j: True) if mundo == 'desde_2019' else (lambda j: j <= k)
    return {j: (meses.con_regla if con_regla(j) else meses.crudo)(sumar_meses(test, -j)) for j in (0, 1, 2)}


class EstadoConRegla:
    """Lo que armar_entrenamiento le pide a la base, pero con las features del estado que
    hubiera dejado la regla: las de cada mes se rehacen desde los crudos con la regla."""

    def __init__(self, bd, meses):
        self.bd, self.meses = bd, meses

    def leer_tabla(self, nombre, corrida=None):
        return self.bd.leer_tabla(nombre, corrida=corrida)

    def leer_mes(self, categoria, mes, corrida=None, columnas=None):
        assert categoria == 'features' and columnas is None, 'Solo sirve para armar el entrenamiento'
        return rehacer(self.meses.con_regla, mes)


def entrenar_con_regla(bd, modelo, mes, meses):
    """Los modelos que predecirían mes si la regla hubiera estado desde el principio: los
    mismos meses de entrenamiento, con las features del estado que hubiera dejado la regla."""
    ventana = modelo.meses_entrenamiento(sumar_meses(mes, -2))
    neutralizadas = []
    for m in ventana:
        # Sin la regla, rehacer las features desde el crudo tiene que dar las del estado:
        # así la única diferencia con el modelo de hoy es la regla (cada mes se mira una vez)
        if m not in meses.comprobados:
            assert _iguales(rehacer(meses.crudo, m), bd.leer_mes('features', m)), \
                f'Las features de {m} rehechas desde el crudo no coinciden con las del estado'
            meses.comprobados.add(m)
        neutralizadas.append(sum(chequeo == 'drift' and nivel == 'ALERTA'
                                 for chequeo, nivel, _ in meses.lectura(m).values()))
    inicio = time.perf_counter()
    modelos = modelo.entrenar(armar_entrenamiento(EstadoConRegla(bd, meses), ventana))
    print(f'  modelo de {mes} con la regla: train {ventana[0]}-{ventana[-1]} (la regla neutraliza '
          f'{", ".join(str(n) for n in neutralizadas)} variables) · '
          f'{(time.perf_counter() - inicio) / 60:.1f} min', flush=True)
    return modelos


# ------------------------------------------------------------------ resumen

def resumen(salida, distorsion):
    """Junta los resultados_<mes>_<mundo>.csv en resumen.csv y muestra cada caso contra el
    control (ganancia con el N de M-2, en millones). Si está la salida de
    backtest_distorsion.py, pone al lado los mismos casos con el pipeline de hoy."""
    partes = [pd.read_csv(a) for a in sorted(salida.glob('resultados_*_*.csv'))]
    if not partes:
        return
    r = pd.concat(partes, ignore_index=True)
    r['lugar'] = r['lugar'].fillna('')
    r = r.drop_duplicates(['mes', 'mundo', 'grupo', 'lugar', 'caso'])
    r.to_csv(salida / 'resumen.csv', index=False)
    sin_tocar = r[r['caso'] == 'control'].set_index('mes')
    d = r[r['caso'] != 'control'].copy()
    d['d_gan'] = d['gan_n_m2'] - d['mes'].map(sin_tocar['gan_n_m2'])
    grupos = [g for g in dict.fromkeys(d['grupo']) if g != SANA]

    print('\n== Control: el mes como está en el estado ==')
    print(sin_tocar[['auc', 'gan_n_m2', 'gan_n_control', 'gan_max']].round(4).to_string())

    sana = d[d['caso'] == SANA]
    print('\n== Mes sano: ganancia con la regla menos la del control, con el N de M-2, en millones ==')
    t = sana.pivot_table(index=['mundo', 'lugar'], columns='mes', values='d_gan', aggfunc='sum')
    print(t.assign(suma=t.sum(axis=1, min_count=len(t.columns))).round(1).to_string())
    print('variables que no están rotas y la regla neutraliza en M:',
          sana.drop_duplicates('mes').set_index('mes')['neutralizadas'].to_dict())

    # Los mismos casos con el pipeline de hoy, de backtest_distorsion.py
    hoy = None
    if (distorsion / 'resumen.csv').exists():
        hoy = pd.read_csv(distorsion / 'resumen.csv')
        base = hoy[hoy['caso'] == 'control'].set_index('mes')['gan_n_m2']
        hoy = hoy[hoy['caso'] != 'control'].assign(d_gan=lambda x: x['gan_n_m2'] - x['mes'].map(base))

    def tabla(datos):
        return (datos.pivot_table(index='grupo', columns='caso', values='d_gan', aggfunc='sum')
                .reindex(index=grupos, columns=DISTORSIONES))

    for mundo in [m for m in MUNDOS if (d['mundo'] == m).any()]:
        del_mundo = d[(d['mundo'] == mundo) & (d['caso'] != SANA)]
        tests = sorted(del_mundo['mes'].unique())
        for lugar in LUGARES:
            filas = {}
            if hoy is not None:
                h = hoy[hoy['mes'].isin(tests) & (hoy['lugar'] == lugar)]
                filas['hoy: queda como llega'] = tabla(h[h['caso'].isin(DISTORSIONES)])
                na = h[h['caso'] == 'na'].groupby('grupo')['d_gan'].sum()
                filas['hoy, sabiendo cuáles son: NA al grupo'] = pd.DataFrame({c: na for c in DISTORSIONES}).reindex(grupos)
            filas[f'regla {mundo}'] = tabla(del_mundo[del_mundo['lugar'] == lugar])
            orden = [f for f in ('hoy: queda como llega', f'regla {mundo}', 'hoy, sabiendo cuáles son: NA al grupo')
                     if f in filas]
            junta = pd.concat(filas, names=['', 'grupo']).swaplevel()
            junta = junta.reindex(pd.MultiIndex.from_product([grupos, orden]))
            print(f'\n== Regla {mundo}, distorsión en {lugar}, meses {", ".join(str(t) for t in tests)} sumados: '
                  f'ganancia con el N de M-2 menos la del control, en millones ==')
            print(junta.round(1).to_string())

    en_m = d[(d['caso'] != SANA) & (d['lugar'] == 'M')].drop_duplicates(['mes', 'grupo', 'caso'])
    cuenta = en_m.groupby(['grupo', 'caso'])['del_grupo'].agg(['min', 'max'])
    cuenta['texto'] = np.where(cuenta['min'] == cuenta['max'], cuenta['min'].astype(str),
                               cuenta['min'].astype(str) + ' a ' + cuenta['max'].astype(str))
    print('\n== Variables del grupo que la regla neutraliza, según el mes ==')
    print(cuenta['texto'].unstack('caso').reindex(index=grupos, columns=DISTORSIONES).to_string())


if __name__ == '__main__':
    main()
