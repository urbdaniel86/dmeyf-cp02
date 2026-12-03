"""Genera los archivos de ensayo 202001.csv ... 202006.csv en datos/inputs_prueba/,
con el formato exacto de la consigna: separador coma, con encabezado, sin clase.

También puede generar versiones saboteadas (una columna borrada, una variable en cero,
clientes faltantes) para probar la validación antes de que lo haga la cátedra.

    python herramientas/preparar_inputs.py
    python herramientas/preparar_inputs.py --sabotear columna --mes 202003 --variable mpayroll
    python herramientas/preparar_inputs.py --sabotear clientes --mes 202003 --fraccion 0.1

Los saboteados van a datos/inputs_prueba/saboteados/<tipo>/<yyyymm>.csv: mismo nombre que el
original, para que el pipeline los tome igual.
"""
import argparse
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herramientas.funciones_comunes import (COL_CLIENTE, COL_MES, asegurar_dataset,
                                            cargar_config, ruta, sumar_meses)

SABOTAJES = ('columna', 'ceros', 'clientes')


def generar_ensayo(cfg):
    """Escribe un csv por mes del período de ensayo, ordenado por cliente."""
    dataset = asegurar_dataset(cfg)
    destino = ruta(cfg, 'inputs_prueba')
    destino.mkdir(parents=True, exist_ok=True)
    desde, hasta = cfg['meses']['ensayo']

    con = duckdb.connect()
    # sample_size=-1: infiere los tipos mirando todo el archivo, no solo el principio
    con.execute(f"""CREATE TABLE ensayo AS SELECT * FROM read_csv('{dataset.as_posix()}', sample_size=-1)
                    WHERE {COL_MES} BETWEEN {desde} AND {hasta}""")
    mes = desde
    while mes <= hasta:
        archivo = destino / f'{mes}.csv'
        con.execute(f"""COPY (SELECT * FROM ensayo WHERE {COL_MES} = {mes} ORDER BY {COL_CLIENTE})
                        TO '{archivo.as_posix()}' (HEADER, DELIMITER ',')""")
        filas = con.execute(f'SELECT count(*) FROM ensayo WHERE {COL_MES} = {mes}').fetchone()[0]
        print(f'{archivo}: {filas:,} clientes')
        mes = sumar_meses(mes, 1)


def sabotear(df, tipo, variable, fraccion):
    """Una versión rota del mes, para ver que la validación la detecta."""
    if tipo == 'columna':
        return df.drop(columns=variable)
    if tipo == 'ceros':
        return df.assign(**{variable: 0})
    if tipo == 'clientes':
        return df.sample(frac=1 - fraccion, random_state=0).sort_values(COL_CLIENTE)
    raise ValueError(f'Sabotaje desconocido: {tipo}')


def generar_saboteado(cfg, tipo, mes, variable, fraccion):
    origen = ruta(cfg, 'inputs_prueba') / f'{mes}.csv'
    if not origen.exists():
        sys.exit(f'No existe {origen}: corré primero preparar_inputs.py sin --sabotear')
    destino = ruta(cfg, 'inputs_prueba') / 'saboteados' / tipo / f'{mes}.csv'
    destino.parent.mkdir(parents=True, exist_ok=True)
    sabotear(pd.read_csv(origen, low_memory=False), tipo, variable, fraccion).to_csv(destino, index=False)
    print(f'{destino}: {tipo} saboteado')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--sabotear', choices=SABOTAJES,
                        help='columna: la borra · ceros: la pone en 0 · clientes: saca una fracción')
    parser.add_argument('--mes', type=int, help='mes a sabotear (yyyymm)')
    parser.add_argument('--variable', default='mpayroll', help='para columna y ceros')
    parser.add_argument('--fraccion', type=float, default=0.1, help='para clientes')
    args = parser.parse_args()

    cfg = cargar_config()
    if args.sabotear:
        if args.mes is None:
            parser.error('--sabotear necesita --mes')
        generar_saboteado(cfg, args.sabotear, args.mes, args.variable, args.fraccion)
    else:
        generar_ensayo(cfg)


if __name__ == '__main__':
    main()
