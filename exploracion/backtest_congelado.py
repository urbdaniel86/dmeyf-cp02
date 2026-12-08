"""Backtest de 2019: ¿reentrenar cada mes o congelar el modelo?

Con H2 (modelos/modelo_c.py, 5 semillas, sin undersampling):
- Congelado: se entrena una vez con 201901-201906 (la primera ventana de 6 meses que
  entra en 2019) y predice 201908, 201909 y 201910.
- Reentrenado: para cada mes M se entrena con los 6 meses que terminan en M-2.
En 201908 los dos son el mismo modelo; la comparación está en 201909 (congelado con un
mes de atraso) y 201910 (dos meses de atraso). No escribe el estado del pipeline.

Uso: python exploracion/backtest_congelado.py [salida]   (default ~/corridas/backtest_congelado)
"""
import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from herramientas.funciones_comunes import (COL_CLASE, COL_CLIENTE, COL_MES, COL_PROB, auc,
                                            armar_entrenamiento, cargar_config,
                                            corte_por_vecinos, curva_ganancia, sumar_meses)
from pipeline.base_datos import BaseDatos

MODELO = 'modelos.modelo_c'
TESTS = [201908, 201909, 201910]


def main():
    salida = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / 'corridas' / 'backtest_congelado')
    salida.mkdir(parents=True, exist_ok=True)
    cfg = cargar_config()
    bd = BaseDatos(cfg)
    modelo = importlib.import_module(MODELO)
    clases = bd.leer_tabla('clases')

    def entrenar(ultimo_con_clase):
        meses = modelo.meses_entrenamiento(ultimo_con_clase)
        inicio = time.perf_counter()
        modelos = modelo.entrenar(armar_entrenamiento(bd, meses))
        print(f'  entrenado con {meses[0]}-{meses[-1]} · {(time.perf_counter() - inicio) / 60:.1f} min',
              flush=True)
        return modelos

    def predecir_y_guardar(modelos, mes, nombre):
        f = bd.leer_mes('features', mes)
        p = pd.DataFrame({COL_CLIENTE: f[COL_CLIENTE].to_numpy(), COL_PROB: modelo.predecir(modelos, f)})
        clase = clases.loc[clases[COL_MES] == mes, [COL_CLIENTE, COL_CLASE]]
        p.merge(clase, on=COL_CLIENTE).to_parquet(salida / f'{nombre}_{mes}.parquet', index=False)

    print('Congelado:', flush=True)
    congelado = entrenar(sumar_meses(TESTS[0], -2))
    for mes in TESTS:
        predecir_y_guardar(congelado, mes, 'congelado')
        if mes == TESTS[0]:
            predecir_y_guardar(congelado, mes, 'reentrenado')   # mismo modelo
    print('Reentrenado:', flush=True)
    for mes in TESTS[1:]:
        predecir_y_guardar(entrenar(sumar_meses(mes, -2)), mes, 'reentrenado')

    filas = []
    for nombre in ('congelado', 'reentrenado'):
        for mes in TESTS:
            df = pd.read_parquet(salida / f'{nombre}_{mes}.parquet')
            curva = curva_ganancia(df, cfg)
            n, g = corte_por_vecinos(curva, cfg['corte']['ventana_vecinos'])
            filas.append({'modelo': nombre, 'mes': mes, 'auc': auc(df),
                          'ganancia ±200 (M)': g / 1e6, 'N ±200': n,
                          'ganancia máx (M)': curva.max() / 1e6, 'N máx': int(np.argmax(curva)) + 1})
    r = pd.DataFrame(filas)
    r.to_csv(salida / 'comparacion.csv', index=False)
    pd.set_option('display.width', 200)
    print(r.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
