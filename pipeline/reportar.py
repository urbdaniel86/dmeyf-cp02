"""Etapa 5. REPORTAR.

Arma el reporte acumulativo en reportes/ leyendo solo la base de métricas (no calcula
nada). Tres bloques:
- Datos (sin clase, de M): clientes, variables neutralizadas, drift.
- Modelos (con clase, de M-2): AUC y ganancia por modelo, corte elegido y vecinos, campeón.
- Operación: tiempo por etapa, reentrenamientos.

Primera versión: un HTML simple (reportes/reporte.html) con tablas. El bloque Modelos
muestra la tabla metricas tal como la deja evaluar.py; el formato definitivo del dashboard
lo decide el grupo.
"""
import html

import pandas as pd

from herramientas.funciones_comunes import ruta

ETAPA = 'reportar'


def ejecutar(mes, bd, cfg):
    bloques = [('Datos (sin clase, de cada mes)', _bloque_datos(bd.leer_tabla('validacion', corrida=mes))),
               ('Modelos (con clase, de M-2)', _bloque_modelos(bd.leer_tabla('metricas', corrida=mes))),
               ('Operación (segundos por etapa)', _bloque_operacion(bd.leer_tabla('tiempos', corrida=mes)))]
    cuerpo = '\n'.join(f'<h2>{titulo}</h2>\n{contenido}' for titulo, contenido in bloques)
    destino = ruta(cfg, 'reportes') / 'reporte.html'
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(_PLANTILLA.format(mes=mes, cuerpo=cuerpo), encoding='utf-8')
    bd.marcar_etapa(mes, ETAPA)
    print(f'Reportar {mes}: {destino}')


def _tabla(df):
    return df.to_html(index=False, border=0, na_rep='', float_format=lambda x: f'{x:,.2f}')


def _bloque_datos(validacion):
    if validacion is None or validacion.empty:
        return '<p>Todavía no hay meses validados.</p>'
    filas = []
    for mes, v in validacion.groupby('mes_corrida'):
        clientes = v.loc[(v['nivel'] == 'INFO') & (v['chequeo'] == 'clientes'), 'valor']
        alertas = v[v['nivel'] == 'ALERTA']
        neutralizadas = sorted(v.loc[v['neutralizar'].astype(bool), 'variable'].dropna())
        filas.append({'mes': mes,
                      'clientes': int(clientes.iloc[0]) if len(clientes) else None,
                      'alertas': len(alertas),
                      'drift (alerta)': int((alertas['chequeo'] == 'drift').sum()),
                      'neutralizadas': len(neutralizadas),
                      'cuáles': html.escape(', '.join(neutralizadas))})
    return _tabla(pd.DataFrame(filas))


def _bloque_modelos(metricas):
    if metricas is None or metricas.empty:
        return '<p>Todavía no hay métricas de modelos (llegan con evaluar.py).</p>'
    return _tabla(metricas)


def _bloque_operacion(tiempos):
    if tiempos is None or tiempos.empty:
        return '<p>Todavía no hay tiempos registrados.</p>'
    tabla = tiempos.pivot_table(index='mes_corrida', columns='etapa', values='segundos', aggfunc='last')
    tabla['total (min)'] = tabla.sum(axis=1) / 60
    return _tabla(tabla.reset_index().rename(columns={'mes_corrida': 'mes'}))


_PLANTILLA = """<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<title>Reporte del pipeline</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #222; }}
table {{ border-collapse: collapse; margin-bottom: 1.5rem; }}
th, td {{ padding: .3rem .8rem; border-bottom: 1px solid #ddd; text-align: right; }}
th {{ background: #f3f3f3; }}
</style></head>
<body>
<h1>Reporte del pipeline · hasta {mes}</h1>
<p>Los tiempos de cada mes no incluyen esta etapa ni el commit.</p>
{cuerpo}
</body></html>
"""
