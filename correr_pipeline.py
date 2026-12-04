"""Procesa el mes que está en input/. Es el comando que se corre en clase.

Busca el único <yyyymm>.csv en input/ y corre las cinco etapas en orden:
validar -> actualizar -> evaluar -> predecir -> reportar.

Checkpoint: cada etapa escribe en estado/staging/<yyyymm>/ y deja una marca al terminar.
Si una corrida anterior del mismo mes se cayó, retoma desde la primera etapa sin marca.
Al final hace el commit: pasa el staging a la base, marca el mes como procesado y mueve
el csv a input/procesados/.

Opciones:
  --desde <etapa>   fuerza a correr desde una etapa (por ejemplo, si se corrigió código)
  --reiniciar-mes   descarta el staging del mes y empieza de cero

Registra el tiempo de cada etapa (límite: 15 minutos por mes) en la tabla tiempos, y una
copia del config.yaml de la corrida en la tabla configs.
"""
import argparse
import importlib
import os
import sys
import time

import pandas as pd
import yaml

from herramientas.funciones_comunes import (RAIZ, FrenoDePipeline, cargar_config,
                                            mes_de_archivo, ruta)
from pipeline.base_datos import BaseDatos

ETAPAS = ['validar', 'actualizar', 'evaluar', 'predecir', 'reportar']


def buscar_archivo(cfg):
    """El único <yyyymm>.csv de input/. STOP si no hay ninguno o hay más de uno."""
    archivos = sorted(ruta(cfg, 'input').glob('*.csv'))
    if not archivos:
        raise FrenoDePipeline('No hay ningún csv en input/')
    if len(archivos) > 1:
        raise FrenoDePipeline(f'Hay {len(archivos)} csv en input/ '
                              f'({", ".join(a.name for a in archivos)}): tiene que haber uno solo')
    return archivos[0]


def mover_a_procesados(archivo, cfg):
    destino = ruta(cfg, 'procesados') / archivo.name
    destino.parent.mkdir(parents=True, exist_ok=True)
    os.replace(archivo, destino)   # si el mes se deshizo y se vuelve a correr, pisa el anterior
    return destino


def correr_etapa(etapa, archivo, mes, bd, cfg):
    """Corre una etapa y devuelve los segundos que tardó."""
    modulo = importlib.import_module(f'pipeline.{etapa}')
    if not hasattr(modulo, 'ejecutar'):
        raise FrenoDePipeline(f'La etapa {etapa} todavía no está implementada')
    inicio = time.perf_counter()
    # validar recibe el archivo (todavía no hay nada en la base); las demás, el mes
    modulo.ejecutar(archivo if etapa == 'validar' else mes, bd, cfg)
    return time.perf_counter() - inicio


def registrar_tiempo(bd, mes, etapa, segundos):
    """Suma la etapa a la tabla tiempos del staging (si se repite, reemplaza su fila)."""
    previo = bd.leer_tabla('tiempos', corrida=mes)
    filas = []
    if previo is not None:
        filas = previo[(previo['mes_corrida'] == mes) & (previo['etapa'] != etapa)]
        filas = filas[['etapa', 'segundos']].to_dict('records')
    filas.append({'etapa': etapa, 'segundos': round(segundos, 1)})
    bd.escribir_tabla('tiempos', pd.DataFrame(filas), corrida=mes)
    return sum(f['segundos'] for f in filas)


def main():
    # En Windows, con la salida redirigida (| tee), Python no escribe en UTF-8 y los acentos
    # y los "·" salen rotos
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--desde', choices=ETAPAS, help='corre desde esta etapa aunque tenga marca')
    parser.add_argument('--reiniciar-mes', action='store_true',
                        help='descarta el staging del mes y empieza de cero')
    args = parser.parse_args()

    cfg = cargar_config()
    bd = BaseDatos(cfg)
    try:
        archivo = buscar_archivo(cfg)
        mes = mes_de_archivo(archivo)
        if mes is None:
            raise FrenoDePipeline(f'El nombre de {archivo.name} no es <yyyymm>.csv')

        # Si el commit terminó pero se cortó antes de mover el csv, solo falta moverlo
        if mes in bd.meses_procesados() and not (ruta(cfg, 'procesados') / archivo.name).exists():
            print(f'{mes} ya estaba procesado (la corrida anterior se cortó después del commit): '
                  f'se mueve a {mover_a_procesados(archivo, cfg)}')
            return

        if args.reiniciar_mes:
            bd.descartar_staging(mes)
            print(f'Staging de {mes} descartado: empieza de cero')

        print(f'=== Corrida de {mes} ===', flush=True)
        forzar = False
        total = 0.0
        for i, etapa in enumerate(ETAPAS, start=1):
            forzar = forzar or etapa == args.desde
            if bd.etapa_terminada(mes, etapa) and not forzar:
                print(f'\n{i}/{len(ETAPAS)} {etapa}: ya estaba terminada, se saltea', flush=True)
                continue
            print(f'\n{i}/{len(ETAPAS)} {etapa}', flush=True)
            segundos = correr_etapa(etapa, archivo, mes, bd, cfg)
            total = registrar_tiempo(bd, mes, etapa, segundos)
            print(f'    terminó en {segundos:.0f} s', flush=True)

        # Recién acá: un STOP de validar no tiene que dejar nada escrito
        bd.escribir_tabla('configs', pd.DataFrame({'config': [yaml.safe_dump(cfg, allow_unicode=True)]}),
                          corrida=mes)
        bd.commit(mes)
        destino = mover_a_procesados(archivo, cfg)
    except FrenoDePipeline as e:
        print(f'\nSTOP: {e}', flush=True)
        sys.exit(1)

    limite = cfg['limite_minutos']
    aviso = '' if total <= limite * 60 else f' · SUPERA EL LÍMITE DE {limite} MINUTOS'
    print(f'\n=== {mes} procesado en {total / 60:.1f} min{aviso} · csv movido a '
          f'{os.path.relpath(destino, RAIZ)} ===\n', flush=True)


if __name__ == '__main__':
    main()
