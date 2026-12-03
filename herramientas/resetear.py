"""Vuelve al estado inicial para empezar a probar de nuevo. Tarda segundos.

Borra estado/, output/, reportes/ y modelos/entrenados/, devuelve a input/ los csv de
input/procesados/ (o los borra) y copia el snapshot de estado_inicial/ (que incluye los
modelos entrenados iniciales).
No reentrena nada: para eso está herramientas/inicializar.py.

    python herramientas/resetear.py              # pregunta antes de borrar
    python herramientas/resetear.py --si         # sin preguntar
    python herramientas/resetear.py --devolver   # los csv procesados vuelven a input/

Por defecto los csv de input/procesados/ se borran: son copias de datos/inputs_prueba/.

También puede deshacer meses en lugar de volver al principio (un "undo"):

    python herramientas/resetear.py --deshacer        # deshace el último mes procesado
    python herramientas/resetear.py --hasta 202006    # deshace hasta que el último sea 202006

Solo se deshacen meses de 2020 en adelante (los que procesó correr_pipeline). Por cada mes
deshecho se borra su output/churn_<yyyymm>.csv; su csv queda en input/procesados/ (con
--devolver, el del mes más viejo deshecho vuelve a input/, listo para correr). El reporte
queda desactualizado hasta la próxima corrida.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herramientas.funciones_comunes import cargar_config, ruta, sumar_meses
from pipeline.base_datos import BaseDatos


def vaciar(carpeta, patron='*'):
    """Borra el contenido de la carpeta que coincide con el patrón, salvo .gitkeep."""
    if not carpeta.exists():
        return 0
    borrados = 0
    for p in carpeta.glob(patron):
        if p.name == '.gitkeep':
            continue
        shutil.rmtree(p) if p.is_dir() else p.unlink()
        borrados += 1
    return borrados


def deshacer(cfg, bd, hasta, preguntar, devolver):
    """Deshace meses, del último para atrás, hasta que el último procesado sea `hasta`."""
    primero = cfg['meses']['ensayo'][0]   # el primer mes que procesa correr_pipeline
    procesados = bd.meses_procesados()
    if not procesados or procesados[-1] < primero:
        sys.exit(f'No hay meses de {primero} en adelante procesados: no hay nada que deshacer')
    if hasta not in procesados or hasta < sumar_meses(primero, -1):
        sys.exit(f'{hasta} no es un mes al que se pueda volver (procesados: {procesados[0]} a '
                 f'{procesados[-1]}; el más viejo posible es {sumar_meses(primero, -1)})')
    a_deshacer = [m for m in procesados if m > hasta]
    if not a_deshacer:
        sys.exit(f'El último mes procesado ya es {hasta}: no hay nada que deshacer')
    if preguntar:
        respuesta = input(f'Se deshacen {", ".join(map(str, reversed(a_deshacer)))}. ¿Seguir? [s/N] ')
        if respuesta.strip().lower() not in ('s', 'si', 'sí'):
            sys.exit('No se tocó nada.')

    # Una corrida a medias del mes siguiente no tiene sentido sobre un estado deshecho
    for staging in sorted(ruta(cfg, 'staging').glob('*')):
        print(f'Se descarta la corrida a medias de {staging.name}')
        bd.descartar_staging(staging.name)
    for _ in a_deshacer:
        mes = bd.deshacer_ultimo()
        (ruta(cfg, 'output') / f'churn_{mes}.csv').unlink(missing_ok=True)
        print(f'{mes} deshecho')

    print(f'Ahora el último mes procesado es {bd.ultimo_mes_procesado()}')
    siguiente = a_deshacer[0]
    archivo = ruta(cfg, 'procesados') / f'{siguiente}.csv'
    if devolver and archivo.exists():
        shutil.move(archivo, ruta(cfg, 'input') / archivo.name)
        print(f'{archivo.name} volvió a input/: listo para correr_pipeline.py')
    else:
        print(f'El próximo a correr es {siguiente}: copiá su csv a input/')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--si', action='store_true', help='no pregunta antes de borrar')
    parser.add_argument('--devolver', action='store_true',
                        help='mueve los csv de input/procesados/ a input/ en lugar de borrarlos')
    deshacer_grupo = parser.add_mutually_exclusive_group()
    deshacer_grupo.add_argument('--deshacer', action='store_true', help='deshace el último mes procesado')
    deshacer_grupo.add_argument('--hasta', type=int, help='deshace meses hasta que el último procesado sea este')
    args = parser.parse_args()

    cfg = cargar_config()
    bd = BaseDatos(cfg)
    if args.deshacer or args.hasta:
        ultimo = bd.ultimo_mes_procesado()
        hasta = args.hasta if args.hasta else (sumar_meses(ultimo, -1) if ultimo else None)
        deshacer(cfg, bd, hasta, not args.si, args.devolver)
        return
    if not bd.existe_snapshot():
        sys.exit(f'No hay snapshot en {ruta(cfg, "estado_inicial")}: '
                 'corré primero herramientas/inicializar.py')
    if not args.si:
        respuesta = input('Se borran estado/, output/, reportes/ y modelos/entrenados/. ¿Seguir? [s/N] ')
        if respuesta.strip().lower() not in ('s', 'si', 'sí'):
            sys.exit('No se tocó nada.')

    bd.restaurar_snapshot()
    salidas = vaciar(ruta(cfg, 'output'), '*.csv')
    reportes = vaciar(ruta(cfg, 'reportes'))

    procesados = sorted(ruta(cfg, 'procesados').glob('*.csv'))
    for archivo in procesados:
        if args.devolver:
            shutil.move(archivo, ruta(cfg, 'input') / archivo.name)
        else:
            archivo.unlink()

    print(f'Estado restaurado: procesado hasta {bd.ultimo_mes_procesado()}')
    print(f'Borrados: {salidas} outputs, {reportes} reportes · {len(procesados)} csv procesados '
          f'{"devueltos a input/" if args.devolver else "borrados"}')
    pendientes = sorted(p.name for p in ruta(cfg, 'input').glob('*.csv'))
    if pendientes:
        print(f'Ojo: en input/ hay {", ".join(pendientes)}; correr_pipeline toma uno solo')


if __name__ == '__main__':
    main()
