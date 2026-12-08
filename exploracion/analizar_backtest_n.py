"""Compara reglas de corte sobre las predicciones de 2019 de backtest_n.py.

Cada regla mira uno o más meses pasados con clase (origen) y decide cuántos enviar en un
mes destino. Se mide la ganancia real del destino con ese corte y lo que se deja sobre la
mesa contra el óptimo del destino (oráculo).

Dos evaluaciones:
- Estricta: destino M, origen M-2 (y la historia hasta M-2), como el pipeline.
- Pares: cualquier origen anterior al destino. No sirve para las reglas de historia,
  pero da más puntos para comparar la ventana de vecinos y N contra umbral.

Uso: python exploracion/analizar_backtest_n.py [carpeta]   (default ~/corridas/backtest_n)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from herramientas.funciones_comunes import (COL_PROB, cargar_config, corte_por_vecinos,
                                            curva_ganancia, sumar_meses)

VENTANAS = [0, 100, 200, 400, 800]


def cargar(carpeta, cfg):
    """{(estrategia, mes): (curva, probabilidades ordenadas de mayor a menor)}"""
    datos = {}
    for f in sorted(carpeta.glob('*_*.parquet')):
        e, mes = f.stem.split('_')
        df = pd.read_parquet(f)
        datos[(e, int(mes))] = (curva_ganancia(df, cfg), np.sort(df[COL_PROB].to_numpy())[::-1])
    return datos


def n_por_umbral(probs, umbral):
    return max(int((probs >= umbral).sum()), 1)


def ganancia(curva, n):
    return curva[min(n, len(curva)) - 1] / 1e6


def reglas_desde_origen(origen, destino_probs):
    """Reglas que usan un solo mes de origen. Devuelve {regla: N en el destino}."""
    curva, probs = origen
    salida = {}
    for k in VENTANAS:
        n, _ = corte_por_vecinos(curva, k)
        salida[f'N vecinos ±{k}'] = n
        if k == 200:
            salida['umbral de prob. (±200)'] = n_por_umbral(destino_probs, probs[n - 1])
    return salida


def main():
    carpeta = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / 'corridas' / 'backtest_n')
    cfg = cargar_config()
    datos = cargar(carpeta, cfg)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)

    filas = []
    for (e, destino), (curva_d, probs_d) in datos.items():
        optimo = curva_d.max() / 1e6
        base = {'estrategia': e, 'destino': destino}
        filas.append({**base, 'origen': None, 'tipo': 'oráculo', 'regla': 'óptimo del destino',
                      'N': int(curva_d.argmax()) + 1, 'gan': optimo, })
        filas.append({**base, 'origen': None, 'tipo': 'sin historia', 'regla': 'prob. ≥ 0,025',
                      'N': n_por_umbral(probs_d, 0.025),
                      'gan': ganancia(curva_d, n_por_umbral(probs_d, 0.025))})
        pasados = sorted(m for (ee, m) in datos if ee == e and m <= sumar_meses(destino, -2))
        for origen in pasados:
            tipo = 'estricta' if origen == sumar_meses(destino, -2) else 'par'
            for regla, n in reglas_desde_origen(datos[(e, origen)], probs_d).items():
                filas.append({**base, 'origen': origen, 'tipo': tipo, 'regla': regla, 'N': n,
                              'gan': ganancia(curva_d, n)})
        # Reglas de historia (estricta): todos los meses con clase hasta M-2
        if pasados and pasados[-1] == sumar_meses(destino, -2):
            ns = [corte_por_vecinos(datos[(e, m)][0], 200)[0] for m in pasados]
            umbrales = [datos[(e, m)][1][n - 1] for m, n in zip(pasados, ns)]
            for regla, n in {'promedio N historia': int(round(np.mean(ns))),
                             'mediana N historia': int(round(np.median(ns))),
                             'promedio umbral historia': n_por_umbral(probs_d, np.mean(umbrales))}.items():
                filas.append({**base, 'origen': pasados[0], 'tipo': 'estricta', 'regla': regla, 'N': n,
                              'gan': ganancia(curva_d, n)})

    r = pd.DataFrame(filas)
    optimos = r[r['tipo'] == 'oráculo'].set_index(['estrategia', 'destino'])['gan']
    r['pierde'] = [optimos[(e, d)] - g for e, d, g in zip(r['estrategia'], r['destino'], r['gan'])]
    r.to_csv(carpeta / 'reglas.csv', index=False)

    print('\n== Curvas: N óptimo, N por vecinos ±200 y su umbral de probabilidad ==')
    for (e, m), (c, p) in sorted(datos.items()):
        n200, _ = corte_por_vecinos(c, 200)
        print(f'{e} {m}: óptimo N {int(c.argmax()) + 1:,} ({c.max() / 1e6:,.1f} M) · '
              f'±200 N {n200:,} · umbral {p[n200 - 1]:.4f} · clientes {len(p):,}')

    print('\n== Estricta (origen M-2): ganancia por destino, M ==')
    est = r[r['tipo'].isin(['estricta', 'oráculo', 'sin historia'])]
    print(est.pivot_table(index='regla', columns=['estrategia', 'destino'], values='gan').round(1))
    print('\n== Estricta: N enviado ==')
    print(est.pivot_table(index='regla', columns=['estrategia', 'destino'], values='N'))

    print('\n== Todos los pares origen < destino-1: pérdida contra el óptimo, M (media y peor) ==')
    pares = r[r['tipo'].isin(['estricta', 'par'])
              & ~r['regla'].str.contains('historia')]
    print(pares.groupby(['estrategia', 'regla'])['pierde'].agg(['count', 'mean', 'max']).round(1))


if __name__ == '__main__':
    main()
