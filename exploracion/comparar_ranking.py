"""Compara las variantes de backtest_ranking.py contra B sin cambios (backtest_n.py).

Por mes: AUC, ganancia en el N por vecinos del propio mes, ganancia máxima y ganancia con
el N de M-2 (como manda el pipeline). Lee ~/corridas/backtest_n y ~/corridas/backtest_ranking.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from herramientas.funciones_comunes import (auc, cargar_config, corte_por_vecinos,
                                            curva_ganancia, sumar_meses)

CORRIDAS = Path.home() / 'corridas'
VARIANTES = {'sin cambios': CORRIDAS / 'backtest_n' / 'B_{}.parquet',
             'agregado': CORRIDAS / 'backtest_ranking' / 'agregado_{}.parquet',
             'reemplazo': CORRIDAS / 'backtest_ranking' / 'reemplazo_{}.parquet'}
TESTS = [201906, 201907, 201908, 201909, 201910]


def main():
    cfg = cargar_config()
    k = cfg['corte']['ventana_vecinos']
    filas = []
    for variante, patron in VARIANTES.items():
        curvas = {}
        for mes in TESTS:
            archivo = Path(str(patron).format(mes))
            if not archivo.exists():
                continue
            df = pd.read_parquet(archivo)
            curvas[mes] = curva_ganancia(df, cfg)
            n, g = corte_por_vecinos(curvas[mes], k)
            filas.append({'variante': variante, 'mes': mes, 'auc': auc(df),
                          'gan_vecinos': g / 1e6, 'gan_max': curvas[mes].max() / 1e6, 'n': n})
        for f in filas:
            m2 = sumar_meses(f['mes'], -2)
            if f['variante'] == variante and m2 in curvas:
                n2, _ = corte_por_vecinos(curvas[m2], k)
                f['gan_N_de_M-2'] = curvas[f['mes']][n2 - 1] / 1e6
    r = pd.DataFrame(filas)
    pd.set_option('display.width', 200)
    for col in ['auc', 'gan_vecinos', 'gan_max', 'gan_N_de_M-2']:
        t = r.pivot_table(index='variante', columns='mes', values=col)
        t['total' if col != 'auc' else 'media'] = t.sum(axis=1) if col != 'auc' else t.mean(axis=1)
        print(f'\n== {col} ==')
        print(t.round(4 if col == 'auc' else 1))


if __name__ == '__main__':
    main()
