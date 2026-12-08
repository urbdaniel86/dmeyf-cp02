"""Backtest de 2019: ¿ayuda rankear los montos dentro del mes contra el drift?

Mismo esquema que backtest_n.py (para cada mes M, entrenar hasta M-2 y predecir M) con el
modelo B y dos variantes de features. La versión sin cambios ya está en
~/corridas/backtest_n (B_<mes>.parquet).
- agregado: a las features de siempre se suma <monto>_rank, el percentil del monto
  dentro de su mes (como en la competencia 01).
- reemplazo: el monto crudo se reemplaza por su percentil (mismo nombre de columna). Los
  lags y deltas quedan en pesos.
Montos: variables crudas que empiezan con m, Master_m o Visa_m. Percentil: (rank - 1) /
(cantidad - 1) dentro del mes, empates al menor, NA queda NA. No escribe el estado.

Uso: python exploracion/backtest_ranking.py [salida]   (default ~/corridas/backtest_ranking)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from herramientas.funciones_comunes import (COL_CLASE, COL_CLIENTE, COL_MES, COL_PROB,
                                            armar_entrenamiento, cargar_config, cargar_modelo,
                                            sumar_meses)
from pipeline.base_datos import BaseDatos

ESTRATEGIA = 'B'
TESTS = [201906, 201907, 201908, 201909, 201910]
VARIANTES = ['agregado', 'reemplazo']


def es_monto(c):
    return '_lag_' not in c and '_delta_' not in c and (
        c.startswith('m') or c.startswith('Master_m') or c.startswith('Visa_m'))


def rankear(df, variante):
    """Aplica la variante a df (uno o varios meses apilados), mes por mes."""
    montos = [c for c in df.columns if es_monto(c)]
    por_mes = df.groupby(COL_MES)[montos]
    rangos = (por_mes.rank(method='min') - 1) / (por_mes.transform('count') - 1)
    if variante == 'agregado':
        return pd.concat([df, rangos.add_suffix('_rank').astype('float32')], axis=1)
    df = df.copy()
    df[montos] = rangos.astype('float32')
    return df


def main():
    salida = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / 'corridas' / 'backtest_ranking')
    salida.mkdir(parents=True, exist_ok=True)
    cfg = cargar_config()
    bd = BaseDatos(cfg)
    modelo = cargar_modelo(ESTRATEGIA)
    clases = bd.leer_tabla('clases')
    for variante in VARIANTES:
        for test in TESTS:
            archivo = salida / f'{variante}_{test}.parquet'
            if archivo.exists():
                print(f'{variante} {test}: ya está, se saltea', flush=True)
                continue
            meses = modelo.meses_entrenamiento(sumar_meses(test, -2))
            inicio = time.perf_counter()
            modelos = modelo.entrenar(rankear(armar_entrenamiento(bd, meses), variante))
            f = rankear(bd.leer_mes('features', test), variante)
            p = pd.DataFrame({COL_CLIENTE: f[COL_CLIENTE].to_numpy(),
                              COL_PROB: modelo.predecir(modelos, f)})
            clase = clases.loc[clases[COL_MES] == test, [COL_CLIENTE, COL_CLASE]]
            p.merge(clase, on=COL_CLIENTE).to_parquet(archivo, index=False)
            print(f'{variante} {test}: train {meses[0]}-{meses[-1]} · '
                  f'{(time.perf_counter() - inicio) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
