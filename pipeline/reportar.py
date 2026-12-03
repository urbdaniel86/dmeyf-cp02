"""Etapa 5. REPORTAR.

Arma el reporte acumulativo en reportes/ leyendo solo la base de métricas (no calcula
nada). Tres bloques:
- Datos (sin clase, de M): clientes, variables neutralizadas, drift.
- Modelos (con clase, de M-2): AUC y ganancia por modelo, corte elegido y vecinos, campeón.
- Operación: tiempo por etapa, reentrenamientos.

Primera versión: un HTML simple (reportes/reporte.html, que queda en staging y el
commit publica) con tablas: avisos del mes,
métricas de cada curva, campeón y envíos, datos, tiempos y reentrenamientos. El formato
definitivo del dashboard lo decide el grupo.
"""
import html

import pandas as pd

ETAPA = 'reportar'


def ejecutar(mes, bd, cfg):
    def tabla(nombre):
        return bd.leer_tabla(nombre, corrida=mes)
    bloques = [('Avisos de este mes', _bloque_avisos(tabla('avisos'), mes)),
               ('Modelos: métricas de cada curva (mes con clase)', _bloque_modelos(tabla('metricas'))),
               ('Decisiones: campeón y envíos de cada mes', _bloque_decisiones(tabla('decisiones'))),
               ('Datos (sin clase, de cada mes)', _bloque_datos(tabla('validacion'))),
               ('Operación (segundos por etapa)', _bloque_operacion(tabla('tiempos'))),
               ('Reentrenamientos', _bloque_reentrenos(tabla('reentrenos')))]
    cuerpo = '\n'.join(f'<h2>{titulo}</h2>\n{contenido}' for titulo, contenido in bloques)
    # Queda en staging: el commit lo publica en reportes/ recién cuando el mes terminó
    bd.escribir_salida(mes, 'reportes', 'reporte.html', _PLANTILLA.format(mes=mes, cuerpo=cuerpo))
    bd.marcar_etapa(mes, ETAPA)
    print(f'Reportar {mes}: reporte.html (se publica en reportes/ con el commit)')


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


def _bloque_avisos(avisos, mes):
    if avisos is None or not (avisos['mes_corrida'] == mes).any():
        return '<p>Sin avisos.</p>'
    items = ''.join(f'<li>{html.escape(a.etapa)}: {html.escape(a.detalle)}</li>'
                    for a in avisos[avisos['mes_corrida'] == mes].itertuples())
    return f'<ul>{items}</ul>'


def _bloque_modelos(metricas):
    """Una fila por mes de curva: ganancia en su N (M de pesos), AUC y N de cada estrategia."""
    if metricas is None or metricas.empty:
        return '<p>Todavía no hay métricas de modelos (llegan con evaluar.py).</p>'
    m = metricas.drop_duplicates(['mes', 'estrategia'], keep='last').assign(
        ganancia=lambda d: d['ganancia_n'] / 1e6, usada=lambda d: d['ganancia_usada'] / 1e6)
    tabla = m.pivot_table(index='mes', columns='estrategia', values=['ganancia', 'usada', 'auc', 'n'],
                          aggfunc='last')
    tabla.columns = [f'{valor} {e}' for valor, e in tabla.columns]
    nota = ('<p>ganancia: en el N de la curva (millones; la que compara el campeón) · usada: con '
            'el N con que de verdad se mandó ese mes · n: corte por vecinos.</p>')
    return nota + _tabla(tabla.reset_index())


def _bloque_decisiones(decisiones):
    if decisiones is None or decisiones.empty:
        return '<p>Todavía no hay decisiones.</p>'
    d = decisiones.drop_duplicates(['mes', 'estrategia'], keep='last')
    envios = d.pivot_table(index='mes', columns='estrategia', values='n_envios', aggfunc='last')
    envios.columns = [f'envíos {e}' for e in envios.columns]
    campeon = d[d['campeon'].fillna(False).astype(bool)].set_index('mes')['estrategia'].rename('campeón')
    return _tabla(envios.join(campeon).reset_index())


def _bloque_reentrenos(reentrenos):
    if reentrenos is None or reentrenos.empty:
        return '<p>Todavía no hubo reentrenamientos.</p>'
    return _tabla(reentrenos.rename(columns={'mes_corrida': 'corrida'}))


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
