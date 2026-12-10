"""Calibra el margen del campeón (campeon.margen) con las predicciones de 2019 de backtest_n.py.

El campeón cambia si la retadora supera su ganancia en M-2 (cada una en su N) por más del
margen. El margen tiene que ser más grande que la diferencia entre A y B que aparece por azar
de la muestra de clientes, sin que ningún modelo sea mejor.

Para medirla, en cada mes donde están A y B se remuestrean los clientes con reposición (el
mismo remuestreo para las dos), se rehace la curva de cada una, su N por vecinos y su ganancia
en N, como en evaluar.py, y se calcula la diferencia relativa (B - A) / |A|. El desvío de esa
diferencia entre remuestreos es el ruido; el margen razonable es la diferencia que el azar
solo supera en un 5 % (una cola) o un 2,5 % de las veces.

Uso: python exploracion/calibrar_margen.py [carpeta] [repeticiones]
     (default ~/corridas/backtest_n y 1000)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from herramientas.funciones_comunes import (COL_CLASE, COL_CLIENTE, COL_PROB, cargar_config,
                                            corte_por_vecinos)

SEMILLA = 20191


def preparar(df, cfg):
    """Ganancia de cada cliente, en el orden en que los estimula la estrategia."""
    g = cfg['ganancia']
    orden = df.sort_values([COL_PROB, COL_CLIENTE], ascending=[False, True], kind='stable')
    valor = np.where(orden[COL_CLASE].to_numpy() == 'BAJA+2', g['acierto'], g['error'])
    return orden.index.to_numpy(), valor.astype(float)


def ganancia_en_n(posiciones, valor, pesos, ventana):
    """Ganancia en el N por vecinos, con cada cliente repetido según su peso del remuestreo."""
    curva = np.cumsum(np.repeat(valor, pesos[posiciones]))
    _, gan = corte_por_vecinos(curva, ventana)
    return gan


def main():
    carpeta = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / 'corridas' / 'backtest_n')
    repeticiones = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    cfg = cargar_config()
    ventana = cfg['corte']['ventana_vecinos']
    rng = np.random.default_rng(SEMILLA)

    meses = sorted(int(f.stem.split('_')[1]) for f in carpeta.glob('A_*.parquet'))
    filas, todas = [], []
    for mes in meses:
        a = pd.read_parquet(carpeta / f'A_{mes}.parquet')
        b = pd.read_parquet(carpeta / f'B_{mes}.parquet')
        # Mismos clientes, mismo índice: así el remuestreo es el mismo para las dos.
        a = a.sort_values(COL_CLIENTE).reset_index(drop=True)
        b = b.set_index(COL_CLIENTE).loc[a[COL_CLIENTE]].reset_index()
        assert (a[COL_CLASE].to_numpy() == b[COL_CLASE].to_numpy()).all()
        pa, va = preparar(a, cfg)
        pb, vb = preparar(b, cfg)
        n = len(a)

        unos = np.ones(n, dtype=int)
        ga, gb = ganancia_en_n(pa, va, unos, ventana), ganancia_en_n(pb, vb, unos, ventana)
        observada = (gb - ga) / abs(ga)

        dif = np.empty(repeticiones)
        for r in range(repeticiones):
            pesos = np.bincount(rng.integers(0, n, n), minlength=n)
            ra = ganancia_en_n(pa, va, pesos, ventana)
            rb = ganancia_en_n(pb, vb, pesos, ventana)
            dif[r] = (rb - ra) / abs(ra)
        centrada = dif - dif.mean()
        todas.append(centrada)
        filas.append({'mes': mes, 'gan_A': ga / 1e6, 'gan_B': gb / 1e6,
                      'B_vs_A': observada, 'desvio': centrada.std(),
                      'p95': np.quantile(centrada, 0.95), 'p975': np.quantile(centrada, 0.975),
                      'B_gana_%': (dif > 0).mean()})
        print(f'{mes}: listo', flush=True)

    tabla = pd.DataFrame(filas)
    todas = np.concatenate(todas)
    pd.options.display.float_format = '{:.3f}'.format
    print(f'\n{repeticiones} remuestreos por mes, ventana ±{ventana}\n')
    print(tabla.to_string(index=False))
    print(f'\nJuntando los meses: desvío {todas.std():.3f}, '
          f'p95 {np.quantile(todas, 0.95):.3f}, p97.5 {np.quantile(todas, 0.975):.3f}')
    print(f'Margen actual: {cfg["campeon"]["margen"]:.3f}')
    tabla.to_csv(carpeta / 'margen.csv', index=False)


if __name__ == '__main__':
    main()
