"""Etapa 5. REPORTAR.

Arma el reporte acumulativo en reportes/ leyendo solo la base de métricas (no calcula
nada). Tres bloques:
- Datos (sin clase, de M): clientes, variables neutralizadas, drift.
- Modelos (con clase, de M-2): AUC y ganancia por modelo, corte elegido y vecinos, campeón.
- Operación: tiempo por etapa, reentrenamientos.

Primera versión: un HTML simple (reportes/reporte_pipeline.html, que queda en staging y el
commit publica) con tablas: avisos y alertas de validación del mes (variable, chequeo,
valor, si se neutralizó), métricas de cada curva, N, ganancia y campeón de cada mes desde
los tests de sep-19, datos, tiempos y reentrenamientos. Más cuatro
gráficos (matplotlib, metidos en el mismo HTML como SVG): ganancia con el N ese mes y con
el N enviado, AUC, N ese mes y N enviado, y tiempo por etapa contra el límite. Si un gráfico falla, el reporte
sale igual sin él: el reporte no frena el mes.

Es un solo reporte, que arranca en sep-19: inicializar.py lo arma al terminar (hasta
201912, con armar_reporte) y cada mes del pipeline lo rehace entero con un mes más.
"""
import base64
import html
import io

import matplotlib
matplotlib.use('Agg')   # sin ventanas: corre en la VM, sin pantalla
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from herramientas.funciones_comunes import campeon_inicial, sumar_meses

ETAPA = 'reportar'

# Colores: uno fijo por estrategia (A, B, C, … en ese orden), así A es siempre azul y B
# siempre naranja, aunque se apague alguna. Las etapas usan los mismos, en su orden
_COLORES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
_TEXTO, _TEXTO_2, _GRILLA, _LIMITE = '#191919', '#666666', '#e7e7e7', '#dc3c3d'
plt.rcParams.update({'svg.fonttype': 'none', 'font.family': 'sans-serif', 'font.size': 9})


def ejecutar(mes, bd, cfg):
    # Queda en staging: el commit lo publica en reportes/ recién cuando el mes terminó
    bd.escribir_salida(mes, 'reportes', 'reporte_pipeline.html',
                       armar_reporte(bd, cfg, mes, corrida=mes))
    bd.marcar_etapa(mes, ETAPA)
    print('    reporte_pipeline.html (se publica en reportes/ con el commit)', flush=True)


# Columnas numéricas de metricas. En los tests del calentamiento no hay N enviado: esas
# columnas vienen vacías y sin tipo numérico, y sin convertirlas las cuentas fallan
_NUMERICAS = ['auc', 'n', 'ganancia_n', 'n_max', 'ganancia_max', 'n_usado', 'ganancia_usada']


def armar_reporte(bd, cfg, mes, corrida=None):
    """El HTML del reporte, con todo lo que hay en el estado hasta mes. Lo usan ejecutar
    (corrida = mes: ve también el staging del mes en curso) e inicializar.py al terminar
    (sin corrida: solo la base, hasta 201912)."""
    def tabla(nombre):
        return bd.leer_tabla(nombre, corrida=corrida)
    metricas = tabla('metricas')
    if metricas is not None:
        metricas = metricas.assign(**{c: pd.to_numeric(metricas[c], errors='coerce')
                                      for c in _NUMERICAS if c in metricas})
    validacion = tabla('validacion')
    bloques = [('Avisos de este mes', _bloque_avisos(tabla('avisos'), mes)),
               ('Alertas de validación de este mes', _bloque_alertas(validacion, mes)),
               ('Evolución de los modelos', _bloque_graficos(metricas)),
               ('Modelos: métricas de cada curva (mes con clase)', _bloque_modelos(metricas)),
               ('Decisiones: N, ganancia y campeón de cada mes',
                _bloque_decisiones(tabla('decisiones'), metricas)),
               ('Datos (sin clase, de cada mes)', _bloque_datos(validacion)),
               ('Operación (segundos por etapa)',
                _bloque_operacion(tabla('tiempos'), cfg['limite_minutos'])),
               ('Reentrenamientos', _bloque_reentrenos(tabla('reentrenos')))]
    cuerpo = '\n'.join(f'<h2>{titulo}</h2>\n{contenido}' for titulo, contenido in bloques)
    return _PLANTILLA.format(mes=mes, cuerpo=cuerpo)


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


def _bloque_alertas(validacion, mes):
    """Las ALERTAS de la validación del mes, una fila por tipo (chequeo y si se neutralizó o
    solo se registró): cuántas variables y cuáles, separadas por comas."""
    if validacion is None or validacion.empty:
        return '<p>Sin alertas.</p>'
    a = validacion[(validacion['mes_corrida'] == mes) & (validacion['nivel'] == 'ALERTA')]
    if a.empty:
        return '<p>Sin alertas.</p>'
    a = a.assign(hizo=a['neutralizar'].astype(bool).map({True: 'se neutraliza (NA)',
                                                          False: 'solo se registra'}))
    filas = []
    for (chequeo, hizo), g in a.groupby(['chequeo', 'hizo'], sort=True):
        variables = sorted(g['variable'].dropna().astype(str))
        filas.append(f'<tr><td>{html.escape(chequeo)}</td><td>{hizo}</td><td>{len(variables)}</td>'
                     f'<td>{html.escape(", ".join(variables))}</td></tr>')
    return ('<table class="alertas"><thead><tr><th>tipo</th><th>qué se hace</th>'
            '<th># variables</th><th>variables</th></tr></thead>'
            f'<tbody>{"".join(filas)}</tbody></table>')


def _bloque_avisos(avisos, mes):
    if avisos is None or not (avisos['mes_corrida'] == mes).any():
        return '<p>Sin avisos.</p>'
    items = ''.join(f'<li>{html.escape(a.etapa)}: {html.escape(a.detalle)}</li>'
                    for a in avisos[avisos['mes_corrida'] == mes].itertuples())
    return f'<ul>{items}</ul>'


# Columnas del bloque de modelos: (columna, título, formato). Cada una sale una vez por
# estrategia, una al lado de la otra, para comparar A con B en la misma medida
_MEDIDAS = [('auc', 'AUC', '{:.4f}'),
            ('n', 'N ese mes (Mes)', '{:,.0f}'),
            ('n_usado', 'N enviado (Mes-2)', '{:,.0f}'),
            ('optima', 'ganancia N ese mes (Mes)', '{:,.1f}'),
            ('real', 'ganancia N enviado (Mes-2)', '{:,.1f}'),
            ('perdida', 'pérdida', '{:,.1f}'),
            ('perdida_pct', 'pérdida (%)', '{:.1f}%')]


def _bloque_modelos(metricas):
    """Una fila por mes de curva: AUC, N ese mes y N enviado, la ganancia con cada uno, y lo que
    se perdió por cortar con el N de dos meses antes, de cada estrategia."""
    if metricas is None or metricas.empty:
        return '<p>Todavía no hay métricas de modelos (llegan con evaluar.py).</p>'
    m = metricas.drop_duplicates(['mes', 'estrategia'], keep='last').assign(
        optima=lambda d: d['ganancia_n'] / 1e6, real=lambda d: d['ganancia_usada'] / 1e6,
        perdida=lambda d: d['optima'] - d['real'],
        perdida_pct=lambda d: 100 * d['perdida'] / d['optima'])
    tabla = m.pivot(index='mes', columns='estrategia', values=[c for c, _, _ in _MEDIDAS])
    salida = pd.DataFrame(index=tabla.index)
    for columna, titulo, formato in _MEDIDAS:
        for e in tabla[columna].columns:
            salida[f'{titulo} {e}'] = tabla[columna][e].map(
                lambda x, f=formato: '' if pd.isna(x) else f.format(x))
    nota = ('<p>Cada fila es un mes cuya clase ya se conoce (llega dos meses después). '
            'Ganancias en millones.</p><ul>'
            '<li><b>N ese mes</b>: el mejor N para ese mes, calculado después de conocer su '
            'clase.</li>'
            '<li><b>N enviado</b>: el N de la curva de M-2, con el que se generó la predicción '
            'de ese mes.</li>'
            '<li><b>pérdida</b>: lo que se dejó de ganar por mandar el N enviado en vez del N '
            'ese mes.</li></ul>')
    return nota + _tabla(salida.reset_index())


def _bloque_decisiones(decisiones, metricas):
    """Una fila por mes desde el primer test del calentamiento: el N de cada estrategia, su
    ganancia y el campeón.
    - Tests (sep y oct-19, las métricas de inicializar.py): el N y la ganancia del corte por
      vecinos sobre la curva del test. En el último test se elige la campeona inicial.
    - Meses enviados (de nov-19 en adelante): el N que se mandó (el de M-2) y su ganancia
      real, que llega con la clase, dos meses después. Antes de que compitan (nov y dic-19)
      figura la campeona inicial."""
    if decisiones is None or decisiones.empty:
        return '<p>Todavía no hay decisiones.</p>'
    d = decisiones.drop_duplicates(['mes', 'estrategia'], keep='last')
    m = (metricas.drop_duplicates(['mes', 'estrategia'], keep='last')
         if metricas is not None else pd.DataFrame(columns=['mes', 'estrategia', 'mes_corrida']))
    estrategias = sorted(set(d['estrategia']) | set(m['estrategia']))
    tests = m[m['mes_corrida'] == 0]
    inicial, mes_inicial = campeon_inicial(metricas, estrategias)

    filas = []
    for mes in sorted(set(tests['mes'])):
        t = tests[tests['mes'] == mes].set_index('estrategia')
        filas.append({'mes': mes, 'tipo': 'test',
                      'campeón': f'{inicial} (inicial)' if mes == mes_inicial else '',
                      **{f'N {e}': t['n'].get(e) for e in estrategias},
                      **{f'ganancia {e}': t['ganancia_n'].get(e) for e in estrategias}})
    for mes in sorted(set(d['mes'])):
        dm = d[d['mes'] == mes].set_index('estrategia')
        real = m[m['mes'] == mes].set_index('estrategia')
        campeon = dm.index[dm['campeon'].fillna(False).astype(bool)]
        hay_clase = not real.empty and real['ganancia_usada'].notna().any()
        filas.append({'mes': mes,
                      'tipo': 'real' if hay_clase else f'real (llega con {sumar_meses(mes, 2)})',
                      'campeón': campeon[0] if len(campeon) else (inicial or ''),
                      **{f'N {e}': dm['n_envios'].get(e) for e in estrategias},
                      **{f'ganancia {e}': real['ganancia_usada'].get(e) if hay_clase else None
                         for e in estrategias}})

    tabla = pd.DataFrame(filas)
    for e in estrategias:
        tabla[f'N {e}'] = tabla[f'N {e}'].map(lambda x: '' if pd.isna(x) else f'{x:,.0f}')
        tabla[f'ganancia {e}'] = tabla[f'ganancia {e}'].map(
            lambda x: '' if pd.isna(x) else f'{x / 1e6:,.1f}')
    columnas = (['mes'] + [f'N {e}' for e in estrategias] + [f'ganancia {e}' for e in estrategias]
                + ['tipo', 'campeón'])
    nota = ('<p>Ganancias en millones. En los <b>tests</b>, el N y la ganancia del corte sobre '
            'la curva del test. En los meses <b>reales</b>, el N que se mandó (el de la curva de '
            'M-2) y lo que se ganó con él, que se conoce dos meses después.</p>')
    return nota + _tabla(tabla[columnas])


def _bloque_reentrenos(reentrenos):
    if reentrenos is None or reentrenos.empty:
        return '<p>Todavía no hubo reentrenamientos.</p>'
    return _tabla(reentrenos.rename(columns={'mes_corrida': 'corrida'}))


def _bloque_operacion(tiempos, limite_minutos):
    if tiempos is None or tiempos.empty:
        return '<p>Todavía no hay tiempos registrados.</p>'
    tabla = tiempos.pivot_table(index='mes_corrida', columns='etapa', values='segundos', aggfunc='last')
    grafico = _grafico_seguro(_grafico_tiempos, tabla, limite_minutos)
    tabla['total (min)'] = tabla.sum(axis=1) / 60
    return grafico + _tabla(tabla.reset_index().rename(columns={'mes_corrida': 'mes'}))


# ------------------------------------------------------------------------------ gráficos

def _bloque_graficos(metricas):
    """Ganancia con el N ese mes y con el N enviado, AUC, y los dos N, por mes y estrategia.
    (optima y real son los nombres internos de esas dos ganancias.)"""
    if metricas is None or metricas.empty:
        return '<p>Todavía no hay métricas de modelos.</p>'
    m = metricas.drop_duplicates(['mes', 'estrategia'], keep='last').assign(
        optima=lambda d: d['ganancia_n'] / 1e6, real=lambda d: d['ganancia_usada'] / 1e6)
    return '\n'.join([
        _grafico_seguro(_grafico_lineas, m,
                        [('optima', 'N ese mes', '-'), ('real', 'N enviado', '--')],
                        'Ganancia por mes (millones): N ese mes (línea llena) y N enviado (punteada)'),
        _grafico_seguro(_grafico_lineas, m, [('auc', '', '-')], 'AUC por mes'),
        _grafico_seguro(_grafico_lineas, m,
                        [('n', 'N ese mes', '-'), ('n_usado', 'N enviado', '--')],
                        'Cantidad de envíos: N ese mes (línea llena) y N enviado (punteada)')])


def _grafico_seguro(funcion, *args):
    """Un gráfico que falla no frena el reporte: sale un aviso en su lugar."""
    try:
        return funcion(*args)
    except Exception as e:   # noqa: BLE001 (el reporte no puede frenar el mes)
        plt.close('all')
        return f'<p>No se pudo armar el gráfico: {html.escape(str(e))}</p>'


def _color(estrategia):
    return _COLORES[(ord(estrategia[0].upper()) - ord('A')) % len(_COLORES)]


def _ejes(titulo):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.set_title(titulo, loc='left', color=_TEXTO, fontsize=10)
    for lado in ('top', 'right', 'left'):
        ax.spines[lado].set_visible(False)
    ax.spines['bottom'].set_color(_GRILLA)
    ax.tick_params(colors=_TEXTO_2, labelsize=8, length=0)
    ax.grid(axis='y', color=_GRILLA, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _meses_en_eje(ax, meses):
    ax.set_xticks(range(len(meses)))
    ax.set_xticklabels([str(m) for m in meses])


def _leyenda(ax):
    ax.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(1.01, 1),
              labelcolor=_TEXTO)


def _a_html(fig, descripcion):
    """El gráfico como SVG dentro del HTML (como imagen: así los gráficos no se pisan)."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format='svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    codigo = base64.b64encode(buffer.getvalue()).decode('ascii')
    return (f'<figure><img alt="{html.escape(descripcion)}" '
            f'src="data:image/svg+xml;base64,{codigo}"></figure>')


def _grafico_lineas(m, series, titulo):
    """Una línea por estrategia y por serie (columna, etiqueta, estilo de línea). Una serie
    sin ningún dato (por ejemplo, la ganancia N enviado de los tests del calentamiento) no se
    dibuja, para que no aparezca en la leyenda."""
    meses = sorted(m['mes'].unique())
    fig, ax = _ejes(titulo)
    for e in sorted(m['estrategia'].unique()):
        d = m[m['estrategia'] == e].set_index('mes').reindex(meses)
        for columna, etiqueta, estilo in series:
            if d[columna].isna().all():
                continue
            ax.plot(range(len(meses)), d[columna], linestyle=estilo, color=_color(e), linewidth=2,
                    marker='o', markersize=6, markeredgecolor='white', markeredgewidth=1.5,
                    label=f'{e} · {etiqueta}' if etiqueta else e)
    _meses_en_eje(ax, meses)
    # Miles con separador (4,500); los valores chicos (AUC) tal cual
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}' if abs(v) >= 1000 else f'{v:g}'))
    _leyenda(ax)
    return _a_html(fig, titulo)


def _grafico_tiempos(tabla, limite_minutos):
    """Minutos por mes, apilados por etapa, contra el límite de la consigna."""
    etapas = [e for e in ('validar', 'actualizar', 'evaluar', 'predecir', 'reportar') if e in tabla]
    minutos = tabla[etapas].fillna(0) / 60
    fig, ax = _ejes(f'Minutos por mes, por etapa (límite: {limite_minutos} min)')
    base = pd.Series(0.0, index=minutos.index)
    for i, etapa in enumerate(etapas):
        ax.bar(range(len(minutos)), minutos[etapa], bottom=base, width=0.6, color=_COLORES[i],
               edgecolor='white', linewidth=0.8, label=etapa)
        base += minutos[etapa]
    ax.axhline(limite_minutos, color=_LIMITE, linewidth=1.5, linestyle='--')
    ax.text(len(minutos) - 0.5, limite_minutos, f' límite {limite_minutos} min', color=_TEXTO_2,
            fontsize=8, va='bottom', ha='right')
    ax.set_ylim(0, max(limite_minutos, base.max()) * 1.15)
    _meses_en_eje(ax, list(minutos.index))
    _leyenda(ax)
    return _a_html(fig, 'Minutos por mes, por etapa')


_PLANTILLA = """<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<title>Reporte del pipeline</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #222; }}
table {{ border-collapse: collapse; margin-bottom: 1.5rem; }}
th, td {{ padding: .3rem .8rem; border-bottom: 1px solid #ddd; text-align: right; }}
th {{ background: #f3f3f3; }}
table.alertas td {{ text-align: left; }}
table.alertas td:last-child {{ max-width: 40rem; }}
figure {{ margin: 0 0 1.5rem; }}
figure img {{ max-width: 100%; }}
</style></head>
<body>
<h1>Reporte del pipeline · hasta {mes}</h1>
<p>Los tiempos de cada mes no incluyen esta etapa ni el commit.</p>
{cuerpo}
</body></html>
"""
