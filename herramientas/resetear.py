"""Vuelve al estado inicial para empezar a probar de nuevo. Tarda segundos.

Borra estado/, output/, reportes/ y modelos/entrenados/, devuelve a input/ los csv de
input/procesados/ (o los borra) y copia el snapshot de estado_inicial/ (que incluye los
modelos entrenados iniciales).
No reentrena nada: para eso está herramientas/inicializar.py.

    python herramientas/resetear.py              # pregunta antes de borrar
    python herramientas/resetear.py --si         # sin preguntar
    python herramientas/resetear.py --devolver   # los csv procesados vuelven a input/

Por defecto los csv de input/procesados/ se borran: son copias de datos/inputs_prueba/.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herramientas.funciones_comunes import cargar_config, ruta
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--si', action='store_true', help='no pregunta antes de borrar')
    parser.add_argument('--devolver', action='store_true',
                        help='mueve los csv de input/procesados/ a input/ en lugar de borrarlos')
    args = parser.parse_args()

    cfg = cargar_config()
    bd = BaseDatos(cfg)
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
