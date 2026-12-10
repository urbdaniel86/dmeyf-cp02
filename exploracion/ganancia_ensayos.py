"""Ganancia real de un mes en varios ensayos archivados, sin correr los meses siguientes.

Sirve para comparar ensayos que corrieron solo un mes (por ejemplo, abril saboteado)
contra uno de referencia. De cada ensayo toma su output archivado,
ensayos/<ensayo>/output/*_churn_<mes>.csv: el del campeón, con todos los clientes del
mes, su probabilidad y si se envió. La clase del mes sale de qué clientes están en los
dos meses siguientes de datos/inputs_prueba/ (calcular_clase), y las métricas, de
medir_predicciones con el N enviado: las mismas cuentas que evaluar.py.
El primer ensayo es la referencia. No lee ni escribe el estado.

    python exploracion/ganancia_ensayos.py --mes 202004 1210_01_E-AB_pipeline 1210_02_E-AB_pipeline
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herramientas.funciones_comunes import (COL_CLASE, COL_CLIENTE, RAIZ, calcular_clase,
                                            cargar_config, medir_predicciones, ruta, sumar_meses)


def clientes(cfg, mes):
    archivo = ruta(cfg, 'inputs_prueba') / f'{mes}.csv'
    if not archivo.exists():
        sys.exit(f'No existe {archivo}: corré primero herramientas/preparar_inputs.py')
    return pd.read_csv(archivo, usecols=[COL_CLIENTE])[COL_CLIENTE]


def output_del_ensayo(ensayo, mes):
    carpeta = RAIZ / 'ensayos' / ensayo / 'output'
    archivos = sorted(carpeta.glob(f'*churn_{mes}.csv'))
    if len(archivos) != 1:
        sys.exit(f'En {carpeta} no hay un único churn_{mes}.csv')
    return pd.read_csv(archivos[0])


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--mes', type=int, required=True, help='mes a medir (yyyymm)')
    parser.add_argument('ensayos', nargs='+', help='carpetas de ensayos/; la primera es la referencia')
    args = parser.parse_args()

    cfg = cargar_config()
    siguiente, subsiguiente = clientes(cfg, sumar_meses(args.mes, 1)), clientes(cfg, sumar_meses(args.mes, 2))

    filas = []
    for ensayo in args.ensayos:
        salida = output_del_ensayo(ensayo, args.mes)
        clase = calcular_clase(salida[COL_CLIENTE], siguiente, subsiguiente)
        df = salida.merge(clase, on=COL_CLIENTE)
        envios = int(salida['enviar'].sum())
        m = medir_predicciones(df, cfg, n_usado=envios)
        filas.append({'ensayo': ensayo, 'clientes': len(salida), 'BAJA+2': int((df[COL_CLASE] == 'BAJA+2').sum()),
                      'envios': envios, 'ganancia': m['ganancia_usada'],
                      'ganancia_max': m['ganancia_max'], 'n_max': m['n_max'], 'auc': m['auc']})

    t = pd.DataFrame(filas)
    t['vs_ref'] = t['ganancia'] / t['ganancia'].iloc[0] - 1
    t = t[['ensayo', 'clientes', 'BAJA+2', 'envios', 'ganancia', 'vs_ref', 'ganancia_max', 'n_max', 'auc']]
    print(f'Ganancia real de {args.mes}, con el N enviado (referencia: {args.ensayos[0]})\n')
    print(t.to_string(index=False, formatters={
        'clientes': '{:,}'.format, 'BAJA+2': '{:,}'.format, 'envios': '{:,}'.format,
        'ganancia': lambda x: f'{x / 1e6:.1f} M', 'vs_ref': '{:+.1%}'.format,
        'ganancia_max': lambda x: f'{x / 1e6:.1f} M', 'n_max': '{:,}'.format, 'auc': '{:.4f}'.format}))


if __name__ == '__main__':
    main()
