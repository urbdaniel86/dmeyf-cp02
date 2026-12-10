"""Sabotea un mes con varios sabotajes a la vez, para probar validar de punta a punta.

Parte del csv limpio de datos/inputs_prueba/<mes>.csv (preparar_inputs.py) y aplica, en
este orden, los sabotajes pedidos. Cada opción de variables acepta varias:
- --columna: borra las variables del archivo (sabotear() de preparar_inputs.py).
- --ceros: las pone en 0 para todos los clientes (sabotear() de preparar_inputs.py).
- --na: las pone en NA para todos los clientes.
- --x1000 y --div1000: les cambian la escala.
- --mitad-cero: las pone en 0 para la mitad de los clientes, sorteada.
- --mezclada: cada cliente recibe los valores de otro (la misma mezcla para todas).
- --clientes: saca esta fracción de clientes al azar (va última, sobre el mes completo).
Las cuatro distorsiones son las de backtest_distorsion.py (su función distorsionar(), con
el sorteo fijado por el mes): el mismo comando da siempre el mismo archivo.

Lo que se espera de validar, por lo que miden los backtests: columna, ceros y na se
marcan (columna faltante o rota) y se neutralizan, salvo una variable que en 2019 ya era
casi toda cero o NA; las distorsiones no son rotas: a lo sumo quedan anotadas como drift.

Guarda en datos/inputs_prueba/saboteados/combinado_<sabotajes>/<mes>.csv, con el mismo
nombre que el original, para que el pipeline lo tome igual. La carpeta nombra los
sabotajes pedidos (combinado_columna, combinado_ceros+clientes...): cada ensayo tiene la
suya y se pueden preparar todos antes de correr. No toca el pipeline ni el estado.

    python exploracion/sabotear_combinado.py --mes 202004 --columna mpayroll ctrx_quarter
    python exploracion/sabotear_combinado.py --mes 202004 --ceros mcuentas_saldo --x1000 mpayroll \\
        --mezclada ctrx_quarter --clientes 0.05
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exploracion.backtest_distorsion import distorsionar
from herramientas.funciones_comunes import cargar_config, ruta
from herramientas.preparar_inputs import sabotear

# Opciones de variables, en el orden en que se aplican
VARIABLES = ['columna', 'ceros', 'na', 'x1000', 'div1000', 'mitad_cero', 'mezclada']
AYUDA = {
    'columna': 'variables a borrar',
    'ceros': 'variables a poner en 0',
    'na': 'variables a poner en NA',
    'x1000': 'variables a multiplicar por 1000',
    'div1000': 'variables a dividir por 1000',
    'mitad_cero': 'variables a poner en 0 para la mitad de los clientes',
    'mezclada': 'variables cuyos valores se mezclan entre clientes',
}


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--mes', type=int, required=True, help='mes a sabotear (yyyymm)')
    for opcion in VARIABLES:
        parser.add_argument(f'--{opcion.replace("_", "-")}', dest=opcion, nargs='+', default=[],
                            help=AYUDA[opcion])
    parser.add_argument('--clientes', type=float, help='fracción de clientes a sacar (0.1 = 10 %%)')
    args = parser.parse_args()

    pedidas = {o: getattr(args, o) for o in VARIABLES}
    if not any(pedidas.values()) and not args.clientes:
        parser.error('pedí al menos un sabotaje: ' + ', '.join(f'--{o.replace("_", "-")}' for o in VARIABLES)
                     + ' o --clientes')
    todas = [v for vs in pedidas.values() for v in vs]
    repetidas = sorted({v for v in todas if todas.count(v) > 1})
    if repetidas:
        parser.error(f'cada variable puede tener un solo sabotaje: {", ".join(repetidas)}')
    if args.clientes is not None and not 0 < args.clientes < 1:
        parser.error('--clientes tiene que estar entre 0 y 1')

    cfg = cargar_config()
    origen = ruta(cfg, 'inputs_prueba') / f'{args.mes}.csv'
    if not origen.exists():
        sys.exit(f'No existe {origen}: corré primero herramientas/preparar_inputs.py')
    df = pd.read_csv(origen, low_memory=False)

    faltan = [v for v in todas if v not in df.columns]
    if faltan:
        sys.exit(f'Estas variables no están en el archivo: {", ".join(faltan)}')

    for opcion, variables in pedidas.items():
        if not variables:
            continue
        if opcion == 'columna':
            for v in variables:
                df = sabotear(df, 'columna', v, None)
        elif opcion == 'ceros':
            for v in variables:
                df = sabotear(df, 'ceros', v, None)
        elif opcion == 'na':
            df = df.assign(**{v: np.nan for v in variables})
        else:
            # Las distorsiones trabajan en float, como en el backtest
            df[variables] = df[variables].astype('float64')
            df = distorsionar(df, variables, opcion, args.mes)
        print(f'{opcion}: {", ".join(variables)}')
    if args.clientes:
        antes = len(df)
        df = sabotear(df, 'clientes', None, args.clientes)
        print(f'clientes: {antes:,} -> {len(df):,} ({args.clientes:.0%} menos)')

    nombre = '+'.join([o for o in VARIABLES if pedidas[o]] + (['clientes'] if args.clientes else []))
    destino = ruta(cfg, 'inputs_prueba') / 'saboteados' / f'combinado_{nombre}' / f'{args.mes}.csv'
    destino.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destino, index=False)
    print(f'{destino}: listo')


if __name__ == '__main__':
    main()
