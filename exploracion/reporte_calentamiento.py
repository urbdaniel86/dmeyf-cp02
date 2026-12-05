"""Reporte del calentamiento de inicializar.py: A y B juntas, de 2019.

Lee del estado (siempre a través de base_datos.py) lo que dejó inicializar.py:
- tabla metricas: los tests de sep-19 y oct-19 de cada estrategia.
- tabla decisiones: cuántos envía cada una en nov-19 y dic-19, y de qué test sale el N.
- tabla calentamientos: la huella del .py de cada estrategia y de features.py.
Solo toma las filas de inicializar (mes_corrida 0): si ya se procesaron meses de 2020,
no se mezclan.

Imprime en la terminal la comparación de A contra B y arma un HTML con las mismas
tablas y gráficos que el reporte del pipeline (reusa los bloques de pipeline/reportar.py).
El HTML queda en exploracion/reporte_calentamiento.html: es una salida, no se commitea.
No escribe nada en el estado.

    python exploracion/reporte_calentamiento.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herramientas.funciones_comunes import RAIZ, cargar_config
from pipeline import reportar
from pipeline.base_datos import BaseDatos

SALIDA = RAIZ / 'exploracion' / 'reporte_calentamiento.html'

# Valores de los experimentos para el test de oct-19 (docstring de inicializar.py). Ojo: ahí
# el N es el pico de la curva (argmax, 16 hilos), no el corte por vecinos del pipeline (8
# hilos). Lo comparable con ellos es el pico del pipeline (n_max, ganancia_max); el corte por
# vecinos da un N menor y una ganancia apenas más baja, y en esa zona la curva es muy plana:
# un cambio chico en los árboles mueve mucho el N y casi nada la ganancia
EXPERIMENTOS = {'A': {'ganancia (M)': 292.3, 'AUC': 0.9232, 'N': 4091},
                'B': {'ganancia (M)': 290.1, 'AUC': 0.9240, 'N': 4011}}

_NUMERICAS = ['auc', 'n', 'ganancia_n', 'n_max', 'ganancia_max', 'n_usado', 'ganancia_usada']


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    bd = BaseDatos(cargar_config())

    metricas = _de_inicializar(bd.leer_tabla('metricas'))
    decisiones = _de_inicializar(bd.leer_tabla('decisiones'))
    calentamientos = bd.leer_tabla('calentamientos')
    if metricas is None or metricas.empty:
        sys.exit('No hay métricas del calentamiento: falta correr herramientas/inicializar.py')
    # En los tests no hay N enviado: esas columnas vienen vacías y sin tipo numérico
    for c in _NUMERICAS:
        if c in metricas:
            metricas[c] = pd.to_numeric(metricas[c], errors='coerce')

    oct19 = _contra_experimentos(metricas)
    print('\nTest de oct-19 contra los experimentos:\n')
    print(oct19.to_string(index=False))
    print('\nTests del calentamiento:\n')
    print(_resumen(metricas).to_string(index=False))
    if decisiones is not None and not decisiones.empty:
        print('\nEnvíos de nov-19 y dic-19:\n')
        print(decisiones[['mes', 'estrategia', 'n_envios', 'origen']].to_string(index=False))

    # Para el HTML, la AUC con 4 decimales (reportar._tabla redondea todo a 2)
    oct19_html = oct19.copy()
    for c in ('AUC', 'exp. AUC'):
        oct19_html[c] = oct19_html[c].map(lambda x: '' if pd.isna(x) else f'{x:.4f}')
    bloques = [('Test de oct-19 contra los experimentos', reportar._tabla(oct19_html)),
               ('Evolución de los modelos', reportar._bloque_graficos(metricas)),
               ('Modelos: métricas de cada test', reportar._bloque_modelos(metricas)),
               ('Decisiones: envíos de nov-19 y dic-19', reportar._bloque_decisiones(decisiones)),
               ('Huellas del calentamiento', _bloque_huellas(calentamientos))]
    cuerpo = '\n'.join(f'<h2>{titulo}</h2>\n{contenido}' for titulo, contenido in bloques)
    html = reportar._PLANTILLA.format(mes='201912', cuerpo=cuerpo).replace(
        'Reporte del pipeline · hasta 201912', 'Reporte del calentamiento · 2019').replace(
        '<p>Los tiempos de cada mes no incluyen esta etapa ni el commit.</p>',
        '<p>Lo que dejó inicializar.py. Los minutos de cada entrenamiento no se guardan en '
        'el estado: están solo en el log de la corrida.</p>')
    SALIDA.write_text(html, encoding='utf-8')
    print(f'\nReporte: {SALIDA}')


def _de_inicializar(tabla):
    """Solo las filas que escribió inicializar.py (mes_corrida 0)."""
    if tabla is None:
        return None
    return tabla[tabla['mes_corrida'] == 0].copy()


def _resumen(metricas):
    m = metricas.sort_values(['mes', 'estrategia'])
    return pd.DataFrame({'mes': m['mes'], 'estrategia': m['estrategia'],
                         'ganancia (M)': (m['ganancia_n'] / 1e6).round(1),
                         'AUC': m['auc'].round(4), 'N': m['n'].astype(int)})


def _contra_experimentos(metricas):
    """El test de oct-19 de cada estrategia al lado de los números de los experimentos.

    Los experimentos informan el pico de la curva: se comparan contra el pico del pipeline
    (n_max, ganancia_max). El corte por vecinos (N y ganancia en N) va aparte, como
    referencia: es el que usa el pipeline para enviar.
    """
    oct19 = metricas[metricas['mes'] == 201910].sort_values('estrategia')
    filas = []
    for r in oct19.itertuples(index=False):
        exp = EXPERIMENTOS.get(r.estrategia, {})
        pico = round(r.ganancia_max / 1e6, 1)
        fila = {'estrategia': r.estrategia,
                'AUC': round(r.auc, 4), 'exp. AUC': exp.get('AUC'),
                'N pico': int(r.n_max), 'exp. N pico': exp.get('N'),
                'ganancia pico (M)': pico, 'exp. ganancia pico (M)': exp.get('ganancia (M)')}
        if exp:
            fila['dif. ganancia pico (%)'] = round(100 * (pico / exp['ganancia (M)'] - 1), 1)
        fila['N vecinos'] = int(r.n)
        fila['ganancia en N vecinos (M)'] = round(r.ganancia_n / 1e6, 1)
        filas.append(fila)
    return pd.DataFrame(filas)


def _bloque_huellas(calentamientos):
    if calentamientos is None or calentamientos.empty:
        return '<p>No hay tabla de calentamientos.</p>'
    return reportar._tabla(calentamientos[['estrategia', 'huella_modelo', 'huella_features']])


if __name__ == '__main__':
    main()
