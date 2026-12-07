"""Vuelve al estado inicial para empezar a probar de nuevo. Tarda segundos.

Borra estado/, output/, reportes/, modelos/entrenados/ y los csv de input/procesados/, y
copia el snapshot de estado_inicial/ (que incluye los modelos entrenados iniciales).
Los originales de input/ tienen que estar en otro lado: datos/inputs_prueba/ en los
ensayos, o donde estén los archivos en la evaluación.

    python herramientas/resetear.py              # pregunta antes de borrar
    python herramientas/resetear.py --si         # sin preguntar

También puede deshacer meses en lugar de volver al principio (un "undo"):

    python herramientas/resetear.py --deshacer        # deshace el último mes procesado
    python herramientas/resetear.py --hasta 202006    # deshace hasta que el último sea 202006

Solo se deshacen meses de 2020 en adelante (los que procesó correr_pipeline). Por cada mes
deshecho se borran su output/churn_<yyyymm>.csv y su csv de input/procesados/: el mes deja
de estar procesado. El reporte queda desactualizado hasta la próxima corrida.

Y puede borrar también lo que dejó inicializar, para construirlo de nuevo:

    python herramientas/resetear.py --desde-cero      # después: herramientas/inicializar.py

Borra lo mismo que el reset normal más estado_inicial/ (el snapshot) y no restaura nada.
Hace falta cuando cambia algo que inicializar no detecta solo (su huella mira el .py de
cada modelo y features.py): inicializar.py, funciones_comunes.py o config.yaml. No toca
datos/ (dataset, parquet, inputs_prueba/ y ensayos).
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


def vaciar_salidas(cfg):
    """Borra los csv de output/ y de input/procesados/, y los reportes."""
    salidas = vaciar(ruta(cfg, 'output'), '*.csv')
    reportes = vaciar(ruta(cfg, 'reportes'))
    procesados = vaciar(ruta(cfg, 'procesados'), '*.csv')
    print(f'Borrados: {salidas} outputs, {reportes} reportes, {procesados} csv procesados')


def confirmar(aviso, preguntar):
    """Si preguntar, muestra el aviso y sale sin tocar nada salvo que respondan que sí."""
    if not preguntar:
        return
    respuesta = input(f'{aviso} ¿Seguir? [s/N] ')
    if respuesta.strip().lower() not in ('s', 'si', 'sí'):
        sys.exit('No se tocó nada.')


def deshacer(cfg, bd, hasta, preguntar):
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
    confirmar(f'Se deshacen {", ".join(map(str, reversed(a_deshacer)))}.', preguntar)

    # Una corrida a medias del mes siguiente no tiene sentido sobre un estado deshecho
    for staging in sorted(ruta(cfg, 'staging').glob('*')):
        print(f'Se descarta la corrida a medias de {staging.name}')
        bd.descartar_staging(staging.name)
    for _ in a_deshacer:
        mes = bd.deshacer_ultimo()
        (ruta(cfg, 'output') / f'churn_{mes}.csv').unlink(missing_ok=True)
        (ruta(cfg, 'procesados') / f'{mes}.csv').unlink(missing_ok=True)
        print(f'{mes} deshecho')

    print(f'Ahora el último mes procesado es {bd.ultimo_mes_procesado()}')
    print(f'El próximo a correr es {a_deshacer[0]}: copiá su csv a input/')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--si', action='store_true', help='no pregunta antes de borrar')
    deshacer_grupo = parser.add_mutually_exclusive_group()
    deshacer_grupo.add_argument('--deshacer', action='store_true', help='deshace el último mes procesado')
    deshacer_grupo.add_argument('--hasta', type=int, help='deshace meses hasta que el último procesado sea este')
    deshacer_grupo.add_argument('--desde-cero', action='store_true',
                                help='borra también estado_inicial/: después hay que correr inicializar.py')
    args = parser.parse_args()

    cfg = cargar_config()
    bd = BaseDatos(cfg)
    if args.deshacer or args.hasta:
        ultimo = bd.ultimo_mes_procesado()
        hasta = args.hasta if args.hasta else (sumar_meses(ultimo, -1) if ultimo else None)
        deshacer(cfg, bd, hasta, not args.si)
        return
    if args.desde_cero:
        confirmar('Se borran estado/, estado_inicial/, output/, reportes/, modelos/entrenados/ y '
                  'los csv de input/procesados/. Después hay que correr inicializar.py.', not args.si)
        bd.borrar_todo()
        print('Estado borrado, snapshot incluido')
        vaciar_salidas(cfg)
        print('Ahora: python herramientas/inicializar.py')
        return
    if not bd.existe_snapshot():
        sys.exit(f'No hay snapshot en {ruta(cfg, "estado_inicial")}: '
                 'corré primero herramientas/inicializar.py')
    confirmar('Se borran estado/, output/, reportes/ y modelos/entrenados/.', not args.si)

    bd.restaurar_snapshot()
    print(f'Estado restaurado: procesado hasta {bd.ultimo_mes_procesado()}')
    vaciar_salidas(cfg)
    pendientes = sorted(p.name for p in ruta(cfg, 'input').glob('*.csv'))
    if pendientes:
        print(f'Ojo: en input/ hay {", ".join(pendientes)}; correr_pipeline toma uno solo')


if __name__ == '__main__':
    main()
