"""Backtest de 2019 para la regla del N: predicciones mes a mes, como el pipeline.

Para cada estrategia y cada mes de test M de 2019 cuya ventana de entrenamiento entra
en 2019: entrena hasta M-2 con el modelo de modelos/, predice M y guarda probabilidad y
clase. No escribe el estado del pipeline: solo lo lee. Las reglas de N se analizan
después sobre estos archivos (analizar_backtest_n.py), sin volver a entrenar.

Uso: python exploracion/backtest_n.py [salida]   (default ~/corridas/backtest_n)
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

ESTRATEGIAS = ['B', 'A']
TESTS = [201904, 201905, 201906, 201907, 201908, 201909, 201910]


def main():
    salida = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / 'corridas' / 'backtest_n')
    salida.mkdir(parents=True, exist_ok=True)
    cfg = cargar_config()
    bd = BaseDatos(cfg)
    primero = cfg['meses']['desarrollo'][0]
    clases = bd.leer_tabla('clases')
    for e in ESTRATEGIAS:
        modelo = cargar_modelo(e)
        for test in TESTS:
            archivo = salida / f'{e}_{test}.parquet'
            meses = modelo.meses_entrenamiento(sumar_meses(test, -2))
            if meses[0] < primero:
                print(f'{e} {test}: la ventana arranca en {meses[0]}, antes de 2019: se saltea', flush=True)
                continue
            if archivo.exists():
                print(f'{e} {test}: ya está, se saltea', flush=True)
                continue
            inicio = time.perf_counter()
            modelos = modelo.entrenar(armar_entrenamiento(bd, meses))
            f = bd.leer_mes('features', test)
            p = pd.DataFrame({COL_CLIENTE: f[COL_CLIENTE].to_numpy(),
                              COL_PROB: modelo.predecir(modelos, f)})
            clase = clases.loc[clases[COL_MES] == test, [COL_CLIENTE, COL_CLASE]]
            p.merge(clase, on=COL_CLIENTE).to_parquet(archivo, index=False)
            print(f'{e} {test}: train {meses[0]}-{meses[-1]} · '
                  f'{(time.perf_counter() - inicio) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
