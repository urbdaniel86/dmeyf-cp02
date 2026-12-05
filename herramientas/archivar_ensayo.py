"""Archiva un ensayo en datos/ensayos/, antes de resetear.

Un ensayo es una prueba: una inicialización sola (--init) o una corrida del pipeline
(202001 a 202006). Se guarda en la carpeta <MMDD>_<nn>_E-<estrategias>_<fase>, por ejemplo
1205_02_E-AB_fase1 (nn: número del ensayo en el día; fase: fase1, fase2 o init). Cada
archivo lleva ese nombre como prefijo: se entiende solo aunque salga de la carpeta.
- reporte/: el reporte del pipeline (copia) y el del calentamiento del que partió (copia
  del último ensayo init con las mismas estrategias, o del que diga --desde).
- output/: los csv de output/ (copia).
- logs/: los logs (se mueven: resetear no limpia datos/ y se juntarían).
- <ensayo>_notas.md: vacío, para anotar qué se probó y qué salió.
Las estrategias y la fase salen de config.yaml: archivar antes de cambiarlo. No toca el
estado ni borra reportes/ ni output/ (eso lo hace resetear).

    python herramientas/archivar_ensayo.py                  # ensayo del pipeline
    python herramientas/archivar_ensayo.py --init           # inicialización sola
    python herramientas/archivar_ensayo.py --probar         # muestra qué haría, sin hacerlo
    python herramientas/archivar_ensayo.py --desde 1205_01_E-AB_init
"""
import argparse
import shutil
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herramientas.funciones_comunes import cargar_config, ruta


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--init', action='store_true', help='archiva una inicialización sola')
    parser.add_argument('--desde', help='ensayo init del que partió (por defecto, el último)')
    parser.add_argument('--probar', action='store_true', help='muestra qué haría, sin hacerlo')
    args = parser.parse_args()

    cfg = cargar_config()
    ensayos, logs = ruta(cfg, 'ensayos'), ruta(cfg, 'logs')
    estrategias = ''.join(cfg['modelos'])
    fase = 'init' if args.init else ('fase2' if cfg['campeon']['competir'] else 'fase1')
    hoy = f'{date.today():%m%d}'
    nombre = f'{hoy}_{_proximo_numero(ensayos, hoy):02d}_E-{estrategias}_{fase}'
    carpeta = ensayos / nombre

    # (acción, origen, destino)
    pasos = []
    if args.init:
        pasos.append(('copiar', ruta(cfg, 'reportes') / 'reporte_init.html',
                      carpeta / 'reporte' / f'{nombre}_reporte.html'))
        pasos.append(('mover', logs / 'inicializar.log', carpeta / 'logs' / f'{nombre}.log'))
    else:
        pasos.append(('copiar', ruta(cfg, 'reportes') / 'reporte_pipeline.html',
                      carpeta / 'reporte' / f'{nombre}_reporte_pipeline.html'))
        init = _init_de_partida(ensayos, estrategias, args.desde)
        if init:
            pasos.append(('copiar', init / 'reporte' / f'{init.name}_reporte.html',
                          carpeta / 'reporte' / f'{init.name}_reporte.html'))
        for csv in sorted(ruta(cfg, 'output').glob('churn_*.csv')):
            pasos.append(('copiar', csv, carpeta / 'output' / f'{nombre}_{csv.name}'))
        for log in sorted(logs.glob('pipeline_*.log')):
            pasos.append(('mover', log, carpeta / 'logs' / f'{nombre}_{log.name}'))

    faltan = [origen for _, origen, _ in pasos if not origen.exists()]
    pasos = [p for p in pasos if p[1].exists()]
    if not pasos:
        sys.exit('No hay nada para archivar.')

    print(f'Ensayo: {nombre}')
    for accion, origen, destino in pasos:
        print(f'  {accion:6} {origen.name}  ->  {destino.relative_to(ensayos)}')
    for origen in faltan:
        print(f'  falta  {origen}')
    if not args.init and not _init_de_partida(ensayos, estrategias, args.desde):
        print(f'  aviso  no hay un ensayo init de E-{estrategias}: va sin reporte del calentamiento')
    if args.probar:
        print('(--probar: no se hizo nada)')
        return

    for accion, origen, destino in pasos:
        destino.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copy2 if accion == 'copiar' else shutil.move)(origen, destino)
    notas = carpeta / f'{nombre}_notas.md'
    notas.write_text(f'# {nombre}\n\nQué se probó:\n\nQué salió:\n', encoding='utf-8')
    print(f'Listo: {carpeta}')


def _proximo_numero(ensayos, hoy):
    """El número del próximo ensayo del día: 1 si es el primero."""
    numeros = [int(c.name.split('_')[1]) for c in ensayos.glob(f'{hoy}_*')
               if c.is_dir() and c.name.split('_')[1].isdigit()]
    return max(numeros, default=0) + 1


def _init_de_partida(ensayos, estrategias, desde):
    """El ensayo init del que partió: el de --desde, o el último con las mismas estrategias."""
    if desde:
        if not (ensayos / desde).is_dir():
            sys.exit(f'No existe el ensayo {desde} en {ensayos}')
        return ensayos / desde
    inits = sorted(ensayos.glob(f'*_E-{estrategias}_init'))
    return inits[-1] if inits else None


if __name__ == '__main__':
    main()
