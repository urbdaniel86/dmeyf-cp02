"""Archiva un ensayo en ensayos/, antes de resetear.

Un ensayo es una prueba: una inicialización sola (--init) o una corrida del pipeline
(202001 a 202006). Se guarda en la carpeta <MMDD>_<nn>_E-<estrategias>_<tipo>, por ejemplo
1205_02_E-AB_pipeline (nn: número del ensayo en el día; tipo: pipeline o init). Cada
archivo lleva ese nombre como prefijo: se entiende solo aunque salga de la carpeta.
- reporte/: reportes/reporte_pipeline.html (copia). Es un solo reporte, que arranca en
  sep-19: el de un ensayo del pipeline ya incluye el calentamiento.
- output/: los csv de output/ (copia).
- logs/: los logs (se mueven: resetear no limpia datos/ y se juntarían).
- <ensayo>_notas.md: un resumen automático, sacado del estado (commit de git, config,
  campeón inicial y, por mes, campeón, envíos, alertas, minutos y ganancia real cuando
  ya hay clase), y dos secciones para completar a mano: qué se probó y qué salió.
Las estrategias salen de config.yaml: archivar antes de cambiarlo. No toca el estado (lo
lee con base_datos.py) ni borra reportes/ ni output/ (eso lo hace resetear).

    python herramientas/archivar_ensayo.py                  # ensayo del pipeline
    python herramientas/archivar_ensayo.py --init           # inicialización sola
    python herramientas/archivar_ensayo.py --probar         # muestra qué haría, sin hacerlo
"""
import argparse
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herramientas.funciones_comunes import RAIZ, campeon_inicial, cargar_config, ruta
from pipeline.base_datos import BaseDatos


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--init', action='store_true', help='archiva una inicialización sola')
    parser.add_argument('--probar', action='store_true', help='muestra qué haría, sin hacerlo')
    args = parser.parse_args()

    cfg = cargar_config()
    ensayos, logs = ruta(cfg, 'ensayos'), ruta(cfg, 'logs')
    estrategias = ''.join(cfg['modelos'])
    tipo = 'init' if args.init else 'pipeline'
    hoy = f'{date.today():%m%d}'
    nombre = f'{hoy}_{_proximo_numero(ensayos, hoy):02d}_E-{estrategias}_{tipo}'
    carpeta = ensayos / nombre

    # (acción, origen, destino)
    pasos = [('copiar', ruta(cfg, 'reportes') / 'reporte_pipeline.html',
              carpeta / 'reporte' / f'{nombre}_reporte_pipeline.html')]
    if args.init:
        pasos.append(('mover', logs / 'inicializar.log', carpeta / 'logs' / f'{nombre}.log'))
    else:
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
    resumen = _resumen(cfg)
    print(f'\nResumen para {nombre}_notas.md:\n{resumen}')
    if args.probar:
        print('\n(--probar: no se hizo nada)')
        return

    for accion, origen, destino in pasos:
        destino.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copy2 if accion == 'copiar' else shutil.move)(origen, destino)
    notas = carpeta / f'{nombre}_notas.md'
    notas.write_text(f'# {nombre}\n\n## Datos del ensayo\n\n{resumen}\n\n'
                     '## Qué se probó\n\n\n## Qué salió\n\n', encoding='utf-8')
    print(f'\nListo: {carpeta}')


def _resumen(cfg):
    """Lo que se puede saber del ensayo sin preguntarle a nadie, en líneas de markdown. Si
    algo falla, lo dice en el resumen: archivar no se frena por esto."""
    try:
        return '\n'.join(_lineas_resumen(cfg))
    except Exception as e:   # noqa: BLE001 (el resumen no puede frenar el archivado)
        return f'- (no se pudo armar el resumen: {e})'


def _lineas_resumen(cfg):
    bd = BaseDatos(cfg)
    estrategias = list(cfg['modelos'])
    yield (f'- Commit: {_commit()} · estrategias {", ".join(estrategias)} · margen '
           f'{cfg["campeon"]["margen"]:.0%} · ventana ±{cfg["corte"]["ventana_vecinos"]}')

    metricas = bd.leer_tabla('metricas')
    if metricas is not None:
        metricas = metricas.drop_duplicates(['mes', 'estrategia'], keep='last').assign(
            ganancia_usada=lambda d: pd.to_numeric(d['ganancia_usada'], errors='coerce'))
    inicial, mes_test = campeon_inicial(metricas, estrategias)
    if inicial:
        yield f'- Campeón inicial: {inicial} (mayor ganancia en el test de {mes_test})'

    decisiones = bd.leer_tabla('decisiones')
    validacion = bd.leer_tabla('validacion')
    tiempos = bd.leer_tabla('tiempos')
    meses = [m for m in bd.meses_procesados() if m >= cfg['meses']['ensayo'][0]]
    for mes in meses:
        partes = []
        if decisiones is not None:
            d = decisiones[(decisiones['mes'] == mes) & decisiones['campeon'].fillna(False).astype(bool)]
            if len(d):
                partes.append(f'campeón {d["estrategia"].iloc[-1]} · envía {int(d["n_envios"].iloc[-1]):,}')
        if validacion is not None:
            v = validacion[(validacion['mes_corrida'] == mes) & (validacion['nivel'] == 'ALERTA')]
            partes.append('alertas: ' + (', '.join(f'{n} {c}' for c, n in v['chequeo'].value_counts().items())
                                         if len(v) else 'ninguna'))
        if tiempos is not None:
            t = tiempos[tiempos['mes_corrida'] == mes]
            if len(t):
                partes.append(f'{t["segundos"].sum() / 60:.1f} min')
        yield f'- {mes}: ' + ' · '.join(partes)

    if metricas is not None:
        reales = metricas[metricas['ganancia_usada'].notna()]
        for mes, g in reales.groupby('mes'):
            ganancias = ' · '.join(f'{r.estrategia} {r.ganancia_usada / 1e6:.1f} M'
                                   for r in g.sort_values('estrategia').itertuples())
            yield f'- Ganancia real de {mes} (con el N enviado): {ganancias}'


def _commit():
    """El commit de git con que se corrió, y si había cambios sin commitear."""
    try:
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=RAIZ,
                                capture_output=True, text=True, check=True).stdout.strip()
        cambios = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=RAIZ,
                                 capture_output=True, text=True, check=True).stdout.strip()
        return f'{commit} (con cambios sin commitear)' if cambios else commit
    except (OSError, subprocess.CalledProcessError):
        return 'desconocido (sin git)'


def _proximo_numero(ensayos, hoy):
    """El número del próximo ensayo del día: 1 si es el primero."""
    numeros = [int(c.name.split('_')[1]) for c in ensayos.glob(f'{hoy}_*')
               if c.is_dir() and c.name.split('_')[1].isdigit()]
    return max(numeros, default=0) + 1


if __name__ == '__main__':
    main()
