"""Etapa 5. REPORTAR.

Arma el reporte acumulativo en reportes/ (reportes/reporte_pipeline.html, que queda en staging
y el commit publica). Es un dashboard interactivo: un solo HTML con los datos adentro (se abre
con doble clic, sin servidor ni internet), con filtro de meses (todos, un rango o uno solo) y
fondo oscuro o claro. Solapas:
- Modelos (con clase, de M-2): resumen de la corrida, ganancia con el N enviado, N y AUC de
  cada estrategia, curva de ganancia acumulada y brecha de las retadoras contra el margen del
  campeón.
- Calidad de datos (sin clase, de M): lo que registró validar (variables rotas, drift,
  columnas) y la tasa de bajas de cada mes con clase.
- Operación: minutos por etapa contra el límite, reentrenamientos.
- Tablas del reporte: el reporte de tablas (avisos y alertas de validación del mes, métricas de
  cada curva, N, ganancia y campeón de cada mes desde los tests de sep-19, datos, tiempos y
  reentrenamientos), con cuatro gráficos de matplotlib metidos como SVG: ganancia con el N ese
  mes y con el N enviado, AUC, N ese mes y N enviado, y tiempo por etapa contra el límite.

Lee solo el estado. Casi todo sale de las tablas tal cual; lo único que calcula es la curva de
ganancia acumulada de las últimas curvas (de predicciones/ y clases, con curva_ganancia) y la
tasa de bajas. Si un gráfico falla, el reporte sale igual sin él; si falla el dashboard, sale el
reporte de tablas solo, con un aviso: el reporte no frena el mes. El logo del encabezado sale de
rutas.logo_reporte y rutas.logo_reporte_claro; si no está, el dashboard sale sin logo.

Es un solo reporte, que arranca en sep-19: inicializar.py lo arma al terminar (hasta 201912,
con armar_reporte) y cada mes del pipeline lo rehace entero con un mes más.
"""
import base64
import html
import io
import json

import matplotlib
matplotlib.use('Agg')   # sin ventanas: corre en la VM, sin pantalla
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from herramientas.funciones_comunes import (COL_CLASE, COL_CLIENTE, COL_MES, agregar_avisos,
                                            campeon_inicial, curva_ganancia, ruta, sumar_meses)

ETAPA = 'reportar'

# Colores de los gráficos de matplotlib: los mismos del dashboard (PALS y las variables de su CSS),
# uno por tema. Cada gráfico se dibuja una vez por tema y el CSS muestra el que corresponde. Las
# estrategias tienen un color fijo (A, B, C, … en ese orden, como en el dashboard), así A es siempre
# violeta y B siempre verde, aunque se apague alguna. Las etapas tienen su propia paleta (ETAPAS en
# el dashboard), con un color fijo cada una y bien distintos entre sí.
_TEMAS = {
    'oscuro': {'colores': ['#9b5cff', '#3ddc84', '#cdb4ff', '#a7f3c4', '#6d28d9'], 'texto': '#ece8fa',
               'texto_2': '#a49cc4', 'grilla': '#2d2052', 'limite': '#f87171', 'fondo': '#150a2e',
               'etapas': {'validar': '#38bdf8', 'actualizar': '#3ddc84', 'evaluar': '#fbbf24',
                          'predecir': '#9b5cff', 'reportar': '#e879f9'}},
    'claro': {'colores': ['#6d28d9', '#059669', '#a78bfa', '#34d399', '#3b0764'], 'texto': '#1e1240',
              'texto_2': '#6b6488', 'grilla': '#e4def0', 'limite': '#dc2626', 'fondo': '#ffffff',
              'etapas': {'validar': '#0284c7', 'actualizar': '#059669', 'evaluar': '#d97706',
                         'predecir': '#6d28d9', 'reportar': '#c026d3'}},
}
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
    return _con_dashboard(mes, bd, cfg, cuerpo, corrida)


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
            ('n', 'N ese mes', '{:,.0f}'),
            ('n_usado', 'N enviado (de M-2)', '{:,.0f}'),
            ('optima', 'ganancia con N ese mes', '{:,.1f}'),
            ('real', 'ganancia con N enviado', '{:,.1f}'),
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
    tabla.columns.name = None   # si no, to_html deja una columna "etapa" vacía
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
    """El gráfico en sus dos versiones, una por tema (el CSS muestra la que corresponde). Un
    gráfico que falla no frena el reporte: sale un aviso en su lugar."""
    try:
        return '\n'.join(funcion(*args, tema) for tema in _TEMAS)
    except Exception as e:   # noqa: BLE001 (el reporte no puede frenar el mes)
        plt.close('all')
        return f'<p>No se pudo armar el gráfico: {html.escape(str(e))}</p>'


def _color(estrategia, tema):
    colores = _TEMAS[tema]['colores'][:4]   # el dashboard reparte las estrategias en los 4 primeros
    return colores[(ord(estrategia[0].upper()) - ord('A')) % len(colores)]


def _ejes(titulo, tema):
    t = _TEMAS[tema]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.set_title(titulo, loc='left', color=t['texto'], fontsize=10)
    for lado in ('top', 'right', 'left'):
        ax.spines[lado].set_visible(False)
    ax.spines['bottom'].set_color(t['grilla'])
    ax.tick_params(colors=t['texto_2'], labelsize=8, length=0)
    ax.grid(axis='y', color=t['grilla'], linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _meses_en_eje(ax, meses):
    ax.set_xticks(range(len(meses)))
    ax.set_xticklabels([str(m) for m in meses])


def _leyenda(ax, tema):
    ax.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(1.01, 1),
              labelcolor=_TEMAS[tema]['texto'])


def _a_html(fig, descripcion, tema):
    """El gráfico como SVG dentro del HTML (como imagen: así los gráficos no se pisan), con fondo
    transparente para que tome el de la página. La clase (g-oscuro o g-claro) dice con qué tema
    se muestra."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format='svg', bbox_inches='tight', transparent=True)
    plt.close(fig)
    codigo = base64.b64encode(buffer.getvalue()).decode('ascii')
    return (f'<figure class="g-{tema}"><img alt="{html.escape(descripcion)}" '
            f'src="data:image/svg+xml;base64,{codigo}"></figure>')


def _grafico_lineas(m, series, titulo, tema):
    """Una línea por estrategia y por serie (columna, etiqueta, estilo de línea). Una serie
    sin ningún dato (por ejemplo, la ganancia N enviado de los tests del calentamiento) no se
    dibuja, para que no aparezca en la leyenda."""
    meses = sorted(m['mes'].unique())
    fig, ax = _ejes(titulo, tema)
    for e in sorted(m['estrategia'].unique()):
        d = m[m['estrategia'] == e].set_index('mes').reindex(meses)
        for columna, etiqueta, estilo in series:
            if d[columna].isna().all():
                continue
            ax.plot(range(len(meses)), d[columna], linestyle=estilo, color=_color(e, tema), linewidth=2,
                    marker='o', markersize=6, markeredgecolor=_TEMAS[tema]['fondo'], markeredgewidth=1.5,
                    label=f'{e} · {etiqueta}' if etiqueta else e)
    _meses_en_eje(ax, meses)
    # Miles con separador (4,500); los valores chicos (AUC) tal cual
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}' if abs(v) >= 1000 else f'{v:g}'))
    _leyenda(ax, tema)
    return _a_html(fig, titulo, tema)


def _grafico_tiempos(tabla, limite_minutos, tema):
    """Minutos por mes, apilados por etapa, contra el límite de la consigna."""
    t = _TEMAS[tema]
    etapas = [e for e in ('validar', 'actualizar', 'evaluar', 'predecir', 'reportar') if e in tabla]
    minutos = tabla[etapas].fillna(0) / 60
    fig, ax = _ejes(f'Minutos por mes, por etapa (límite: {limite_minutos} min)', tema)
    base = pd.Series(0.0, index=minutos.index)
    for etapa in etapas:
        ax.bar(range(len(minutos)), minutos[etapa], bottom=base, width=0.6, color=t['etapas'][etapa],
               edgecolor=t['fondo'], linewidth=0.8, label=etapa)
        base += minutos[etapa]
    ax.axhline(limite_minutos, color=t['limite'], linewidth=1.5, linestyle='--')
    ax.text(len(minutos) - 0.5, limite_minutos, f' límite {limite_minutos} min', color=t['texto_2'],
            fontsize=8, va='bottom', ha='right')
    ax.set_ylim(0, max(limite_minutos, base.max()) * 1.15)
    _meses_en_eje(ax, list(minutos.index))
    _leyenda(ax, tema)
    return _a_html(fig, 'Minutos por mes, por etapa', tema)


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
figure.g-oscuro {{ display: none; }}
</style></head>
<body>
<h1>Reporte del pipeline · hasta {mes}</h1>
<p>Los tiempos de cada mes no incluyen esta etapa ni el commit.</p>
{cuerpo}
</body></html>
"""


# ------------------------------------------------------------------------------ dashboard interactivo
# Un solo HTML con los datos adentro (se abre con doble clic, sin servidor ni internet), armado con
# las mismas tablas del reporte. El reporte de tablas queda en la solapa "Tablas del reporte". Lo
# único que calcula son cosas derivadas de predicciones/ y clases: la curva de ganancia acumulada
# (con curva_ganancia, de funciones_comunes) y la tasa de bajas por mes. Si falla, sale el reporte
# de tablas solo. corrida = None cuando lo arma inicializar.py (lee solo la base, sin staging).

def _con_dashboard(mes, bd, cfg, cuerpo, corrida=None):
    """El mismo reporte_pipeline.html, pero interactivo: el reporte de siempre (cuerpo) queda en
    la solapa "Tablas del reporte". Si el dashboard falla, sale el reporte de siempre y queda un
    aviso (en la tabla avisos si es una corrida del pipeline; en la terminal si es de inicializar)."""
    try:
        datos = json.dumps(_datos_dashboard(mes, bd, cfg, corrida), ensure_ascii=False).replace('</', '<\\/')
        return (_DASHBOARD.replace('__LOGO__', _logo(cfg))
                .replace('__REPORTE__', cuerpo).replace('__DATA__', datos))
    except Exception as e:   # noqa: BLE001 (el reporte no puede frenar el mes)
        aviso = f'No se pudo armar el dashboard interactivo: {e}'
        if corrida:
            agregar_avisos(bd, mes, ETAPA, [aviso])
        else:
            print(f'    {aviso}', flush=True)
        return _PLANTILLA.format(mes=mes, cuerpo=cuerpo)


def _logo(cfg):
    """El logo como imágenes embebidas, una por tema: rutas.logo_reporte (fondo oscuro) y
    rutas.logo_reporte_claro (fondo claro). Si falta la clara se usa la oscura; si faltan las
    dos (o sus claves en config.yaml), el dashboard sale sin logo."""
    def img(clave, clase):
        if clave not in cfg['rutas'] or not ruta(cfg, clave).exists():
            return None
        codigo = base64.b64encode(ruta(cfg, clave).read_bytes()).decode('ascii')
        return f'<img class="{clase}" alt="DMEyF Bank" src="data:image/png;base64,{codigo}">'
    oscuro = img('logo_reporte', 'lo-osc')
    claro = img('logo_reporte_claro', 'lo-cla')
    if oscuro is None:
        return claro.replace('lo-cla', 'lo-osc lo-cla') if claro else ''
    return oscuro + (claro or oscuro.replace('lo-osc', 'lo-cla'))


def _ym(m):
    return 'calentamiento' if int(m) == 0 else f'{int(m) // 100}-{int(m) % 100:02d}'


def _num(x):
    return None if pd.isna(x) else float(x)


def _datos_dashboard(mes, bd, cfg, corrida=None):
    metricas = bd.leer_tabla('metricas', corrida=corrida)
    decisiones = bd.leer_tabla('decisiones', corrida=corrida)
    if metricas is None or metricas.empty or decisiones is None or decisiones.empty:
        raise ValueError('todavía no hay métricas ni decisiones')
    numericas = ['auc', 'n', 'ganancia_n', 'n_max', 'ganancia_max', 'n_usado', 'ganancia_usada']
    metricas = metricas.assign(**{c: pd.to_numeric(metricas[c], errors='coerce') for c in numericas if c in metricas})
    metricas = metricas.dropna(subset=['auc', 'n', 'ganancia_n']).drop_duplicates(['mes', 'estrategia'], keep='last')
    decisiones = decisiones.drop_duplicates(['mes', 'estrategia'], keep='last')
    avisos = bd.leer_tabla('avisos', corrida=corrida)
    corridas = []
    for m, g in decisiones.groupby('mes'):
        c = g[g['campeon'].fillna(False).astype(bool)]
        corridas.append({'mes': _ym(m),
                         'modelo_output': c['estrategia'].iloc[0] if len(c) else ' + '.join(sorted(g['estrategia'])),
                         'n_enviado': _num(c['n_envios'].iloc[0]) if len(c) else None,
                         # Lo que mandó cada estrategia: en el calentamiento no hay campeón y cada
                         # una mandó su propio N
                         'n_envios': {r.estrategia: _num(r.n_envios) for r in g.itertuples()}})
    curvas = _curvas(bd, cfg, metricas, corrida)
    tiempos, reentrenos = _operacion(bd, corrida)
    return {
        'metricas': [{'mes_curva': _ym(r.mes), 'estrategia': r.estrategia, 'auc': float(r.auc),
                      'ganancia': float(r.ganancia_n) / 1e6, 'corte_n': int(r.n),
                      # La ganancia con el N con que se mandó ese mes (en los tests no hay)
                      'ganancia_usada': None if pd.isna(r.ganancia_usada) else float(r.ganancia_usada) / 1e6}
                     for r in metricas.itertuples()],
        'corridas': corridas,
        'avisos': [] if avisos is None else [{'mes': _ym(a.mes_corrida), 'texto': f'{a.etapa}: {a.detalle}'}
                                             for a in avisos[avisos['mes_corrida'] > 0].itertuples()],
        'curvas': curvas,
        'validaciones': _validaciones(bd, corrida), 'bajas': _bajas(bd, corrida),
        'tiempos': tiempos, 'reentrenos': reentrenos,
        'limite': cfg['limite_minutos'], 'margen': cfg['campeon']['margen'],
        'cfg': {k: cfg['validacion'][k] for k in ('caida_clientes_max', 'psi_info', 'psi_alerta')},
    }


def _curvas(bd, cfg, metricas, corrida=None, ultimas=6):
    """Curva de ganancia acumulada de los últimos meses con clase y predicciones guardadas (se
    reduce a ~1.500 puntos: de a 20 hasta los 20.000 primeros clientes, de a 500 después)."""
    clases = bd.leer_tabla('clases', corrida=corrida)
    curvas = []
    if clases is None:
        return curvas
    for mc in sorted(metricas['mes'].unique())[-ultimas:]:
        clase = clases.loc[clases[COL_MES] == mc, [COL_CLIENTE, COL_CLASE]]
        if clase.empty or not bd.existe_mes('predicciones', mc, corrida=corrida):
            continue
        for e, p in bd.leer_mes('predicciones', mc, corrida=corrida).groupby('estrategia'):
            g = curva_ganancia(p.merge(clase, on=COL_CLIENTE), cfg)
            idx = sorted(set(range(0, min(len(g), 20000), 20)) | set(range(0, len(g), 500)) | {len(g) - 1})
            curvas.append({'mes_curva': _ym(mc), 'estrategia': e, 'n': [i + 1 for i in idx],
                           'g': [round(float(g[i]) / 1e6, 2) for i in idx]})
    return curvas


def _bajas(bd, corrida=None):
    """Porcentaje de BAJA+2 y BAJA+1 en cada mes con clase (tabla clases)."""
    clases = bd.leer_tabla('clases', corrida=corrida)
    if clases is None or clases.empty:
        return []
    t = clases.groupby([COL_MES, COL_CLASE]).size().unstack(fill_value=0).reindex(
        columns=['BAJA+1', 'BAJA+2', 'CONTINUA'], fill_value=0)
    total = t.sum(axis=1)
    return [{'mes': _ym(m), 'clientes': int(total[m]), 'baja2': 100 * t.loc[m, 'BAJA+2'] / total[m],
             'baja1': 100 * t.loc[m, 'BAJA+1'] / total[m]} for m in t.index]


def _operacion(bd, corrida=None):
    """Segundos por etapa de cada corrida (tiempos) y reentrenamientos (reentrenos)."""
    t = bd.leer_tabla('tiempos', corrida=corrida)
    r = bd.leer_tabla('reentrenos', corrida=corrida)
    tiempos = [] if t is None else [{'mes': _ym(x.mes_corrida), 'etapa': x.etapa, 'segundos': float(x.segundos)}
                                    for x in t[t['mes_corrida'] > 0].itertuples()]
    reentrenos = [] if r is None else [{'mes': _ym(x.mes_corrida), 'estrategia': x.estrategia,
                                        'meses': str(x.meses), 'segundos': float(x.segundos)}
                                       for x in r.itertuples()]
    return tiempos, reentrenos


def _validaciones(bd, corrida=None):
    """Lo que registró validar.py en cada corrida (tabla validacion: solo los hallazgos), para
    poder ver cualquier mes con el filtro del dashboard."""
    val = bd.leer_tabla('validacion', corrida=corrida)
    if val is None or val.empty:
        return []
    return [_validacion(int(m), bd, val) for m in sorted(val['mes_corrida'].unique()) if m > 0]


def _validacion(mes, bd, val):
    """Lo que registró validar.py en la corrida de mes."""
    v = val[val['mes_corrida'] == mes]
    c = v.loc[(v['nivel'] == 'INFO') & (v['chequeo'] == 'clientes'), 'valor']
    anterior = sumar_meses(mes, -1)   # clientes de M-1: del crudo, igual que validar.py
    previos = len(bd.leer_mes('crudo', anterior, columnas=[COL_CLIENTE])) if bd.existe_mes('crudo', anterior) else None
    caida = v.loc[v['chequeo'] == 'caida_clientes', 'valor']
    nombres = lambda chequeo: sorted(v.loc[v['chequeo'] == chequeo, 'variable'].dropna())   # noqa: E731
    return {'mes': _ym(mes),
            'clientes': int(c.iloc[0]) if len(c) else None,
            'clientes_prev': previos,
            'caida': _num(caida.iloc[0]) if len(caida) else None,
            'rotas': [{'variable': r.variable, 'detalle': r.detalle, 'neutraliza': bool(r.neutralizar)}
                      for r in v[v['chequeo'] == 'rota'].itertuples()],
            'drift': [{'variable': r.variable, 'psi': float(r.valor), 'nivel': r.nivel}
                      for r in v[v['chequeo'] == 'drift'].sort_values('valor', ascending=False).itertuples()],
            'faltantes': nombres('columna_faltante'), 'sobrantes': nombres('columna_sobrante'),
            'tipos': nombres('tipo')}


_DASHBOARD = r"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Reporte del pipeline · DMEyF Bank</title>
<style>
:root{--bg:#0c0020;--card:#150a2e;--card2:#1b0f3a;--txt:#ece8fa;--fuerte:#fff;--mut:#a49cc4;--line:#2d2052;--vio:#9b5cff;--ver:#3ddc84;
 --rojo:#f87171;--ambar:#fbbf24;--th:#ffffff08;--hov:#ffffff06;--tipbg:#1f1342;--tipline:#3d2b6e;--sombra:#0006;--g1:#5b21b633;--g2:#10b98122;
 --al-bg:#3a0d1f;--al-bd:#7f1d3a;--al-tx:#fda4af;--ok-bg:#0a2a1d;--ok-bd:#166a43;--ok-tx:#86efac;--bdr-bg:#4a1024;--bda-bg:#3d2a05;--bda-tx:#fcd34d}
body.claro{--bg:#f5f3fa;--card:#fff;--card2:#fcfbff;--txt:#1e1240;--fuerte:#120a2e;--mut:#6b6488;--line:#e4def0;--vio:#6d28d9;--ver:#047857;
 --rojo:#dc2626;--ambar:#d97706;--th:#1e12400a;--hov:#1e124006;--tipbg:#fff;--tipline:#e4def0;--sombra:#1e124014;--g1:#7c3aed14;--g2:#10b98112;
 --al-bg:#fee2e2;--al-bd:#fecaca;--al-tx:#b91c1c;--ok-bg:#dcfce7;--ok-bd:#bbf7d0;--ok-tx:#166534;--bdr-bg:#fee2e2;--bda-bg:#fef3c7;--bda-tx:#92400e}
body{margin:0;padding:24px 28px;font-family:system-ui,'Segoe UI',sans-serif;color:var(--txt);min-height:100vh;
 background:radial-gradient(900px 420px at 85% -8%,var(--g1),transparent 70%),radial-gradient(700px 380px at 105% 105%,var(--g2),transparent 70%),var(--bg);background-attachment:fixed}
.top{display:flex;align-items:center;gap:26px;flex-wrap:wrap}.top img{height:76px}
.lo-cla{display:none}body.claro .lo-osc{display:none}body.claro .lo-cla{display:block}
.top .tt{border-left:1px solid var(--line);padding-left:24px}.top .tema{margin-left:auto}
.acc{height:2px;margin:16px 0 4px;background:linear-gradient(90deg,var(--vio),var(--ver) 55%,transparent);border-radius:2px}
h1{font-size:22px;margin:0 0 4px;letter-spacing:.2px;color:var(--fuerte)}h2{font-size:15px;margin:0 0 10px;font-weight:600}.mut{color:var(--mut);font-size:13px}
.card{background:linear-gradient(180deg,var(--card2),var(--card));border:1px solid var(--line);border-radius:14px;padding:16px;margin-top:16px;box-shadow:0 8px 28px var(--sombra)}
.res{border-left:3px solid var(--vio)}.res-t{font-weight:600;margin-bottom:8px;color:var(--fuerte)}
.res ul{margin:0;padding:0;list-style:none}.res li{padding:3px 0;line-height:1.45}.res b{color:var(--fuerte)}
.pt{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:8px;vertical-align:middle}
.pt.vio{background:var(--vio)}.pt.ver{background:var(--ver)}.pt.rojo{background:var(--rojo)}.pt.ambar{background:var(--ambar)}
.chips{display:flex;gap:12px;flex-wrap:wrap;margin-top:16px}
.chip{flex:1;min-width:190px;background:linear-gradient(180deg,var(--card2),var(--card));border:1px solid var(--line);border-top:2px solid var(--vio);border-radius:12px;padding:12px 14px}
.chip:nth-child(even){border-top-color:var(--ver)}
.chip b{display:block;font-size:24px;margin-top:4px;color:var(--fuerte);font-variant-numeric:tabular-nums}
.cf{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:6px;min-height:30px}.cs{margin-top:4px;font-size:12px}
.sp{width:120px;height:30px;flex:none}
.dl{font-size:12.5px;font-weight:600;font-variant-numeric:tabular-nums;white-space:nowrap}.dl.up{color:var(--ver)}.dl.down{color:var(--rojo)}.dl.neu{color:var(--mut)}
.alert{background:var(--al-bg);border:1px solid var(--al-bd);color:var(--al-tx);padding:10px 14px;border-radius:12px;margin-top:16px;font-weight:600}
.filtro{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-top:12px}
.filtro label{font-weight:600;font-size:13px}.filtro button{margin:0}.filtro select{padding:7px 14px;border-radius:999px;font-weight:600;border-color:var(--vio)}
.ok{background:var(--ok-bg);border:1px solid var(--ok-bd);color:var(--ok-tx);padding:10px 14px;border-radius:12px;margin-top:16px;font-weight:600}
button{border:1px solid var(--line);background:var(--card);color:var(--txt);padding:7px 14px;border-radius:999px;cursor:pointer;margin:0 6px 6px 0;font:inherit;font-size:13px;transition:border-color .15s,background .15s}
button:hover{border-color:var(--vio)}
button.on{background:linear-gradient(90deg,#7c3aed,#6d28d9);color:#fff;border-color:#8b5cf6;box-shadow:0 0 0 3px #7c3aed33}
select{padding:6px 8px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--txt);font:inherit;font-size:13px}
svg{width:100%;height:auto;display:block;color:var(--txt)}.tabs{margin-top:14px}
.ley{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:12.5px;color:var(--txt);margin:2px 0 6px}
.ley svg{width:22px;height:10px;display:inline-block;vertical-align:middle;margin-right:6px}
#tip{position:fixed;display:none;background:var(--tipbg);color:var(--txt);border:1px solid var(--tipline);border-radius:10px;padding:8px 10px;font-size:13px;pointer-events:none;box-shadow:0 8px 24px var(--sombra);font-variant-numeric:tabular-nums}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}
th{color:var(--mut);font-weight:600;background:var(--th)}
th,td{text-align:right;padding:6px 8px;border-bottom:1px solid var(--line)}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
td{font-variant-numeric:tabular-nums}tr:hover td{background:var(--hov)}
.bd{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;font-weight:600}
.bd.r{background:var(--bdr-bg);color:var(--al-tx)}.bd.a{background:var(--bda-bg);color:var(--bda-tx)}
.bar{display:inline-block;width:160px;background:var(--line);border-radius:4px;vertical-align:middle}.bar i{display:block;height:8px;border-radius:4px}
figure{margin:0 0 1.5rem}figure img{max-width:100%}.g-claro{display:none}body.claro .g-oscuro{display:none}body.claro .g-claro{display:block}#p5 h2{margin-top:1.5rem}
</style></head><body>
<header class="top">__LOGO__<div class="tt"><h1>Reporte del pipeline</h1><div class="mut" id="sub"></div></div><button id="tema" class="tema" onclick="cambiarTema()"></button></header><div class="acc"></div>
<div class="filtro"><label for="fdesde">Desde</label><select id="fdesde" onchange="rango(this.value,null)"></select><label for="fhasta">Hasta</label><select id="fhasta" onchange="rango(null,this.value)"></select><button id="ftodos" onclick="rango('todos')">Todos los meses</button><span id="fnota" class="mut"></span></div>
<div id="resumen"></div>
<div class="tabs"><button id="t1" class="on" onclick="tab(1)">Modelos</button><button id="t2" onclick="tab(2)">Calidad de datos</button><button id="t4" onclick="tab(4)">Operación</button><button id="t5" onclick="tab(5)">Tablas del reporte</button></div>
<div id="p1"><div id="alerta"></div><div class="chips" id="chips"></div>
<div class="card"><div id="btns"></div><svg id="chart" viewBox="0 0 760 320"></svg>
<div class="mut" id="nota1"></div></div>
<div class="card"><h2>Ganancia acumulada según cuántos clientes se envían</h2><div id="cbtns"></div><svg id="cchart" viewBox="0 0 760 320"></svg>
<div class="mut">Las líneas punteadas marcan el N óptimo de cada estrategia: el máximo de la curva suavizada, el corte que hubiera sido mejor ahora que se sabe quién se fue. La roja, el N enviado: el corte que se decidió en ese mes, al predecir, el del campeón (en nov y dic-19, del calentamiento, no hay campeón: una por estrategia, cada una con el N de su test; en los tests de sep y oct-19 no se mandó nada). El zoom siempre llega a mostrar todos los N.</div></div>
<div class="card"><h2>Brecha entre estrategias contra el margen del campeón</h2><svg id="gchart" viewBox="0 0 760 300"></svg><div class="mut" id="gnota"></div></div>
<div class="card tw"><h2>Métricas de cada curva</h2><table id="tabla"></table></div></div>
<div id="p2" style="display:none"><div id="p2a"></div>
<div class="card"><h2>Tasa de bajas por mes</h2><svg id="bchart" viewBox="0 0 760 300"></svg>
<div class="mut">Porcentaje de clientes que resultaron BAJA+2 y BAJA+1 en cada mes con clase. Si cambia mucho de un mes a otro, cambió el problema aunque los modelos estén bien.</div></div></div>
<div id="p4" style="display:none">
<div class="card"><h2>Minutos por etapa</h2><svg id="tchart" viewBox="0 0 760 300"></svg>
<div class="mut">Cada corrida, contra el límite de la consigna. No incluye el commit, y en la última corrida tampoco la etapa reportar: el reporte se arma antes de que termine.</div></div>
<div class="card tw"><h2>Reentrenamientos</h2><table id="rtabla"></table></div></div>
<div id="p5" style="display:none"><div class="card tw">__REPORTE__</div></div>
<div id="tip"></div>
<script>
const D=__DATA__;
const MES=['ene','feb','mar','abr','may','jun','jul','ago','sep','oct','nov','dic'];
const lab=m=>/^\d{4}-\d\d$/.test(m)?MES[+m.slice(5,7)-1]+'-'+m.slice(2,4):m;
const nf=(v,d)=>Number(v).toLocaleString('es-AR',{minimumFractionDigits:d,maximumFractionDigits:d});
const fmt=v=>Math.round(v).toLocaleString('es-AR');
const pc=v=>v==null?'–':nf(100*v,1)+'%';
const EST=[...new Set(D.metricas.map(r=>r.estrategia))].sort();
/* Paleta violeta y verde: una por tema, en orden fijo (A, B, C, D) */
const PALS={oscuro:['#9b5cff','#3ddc84','#cdb4ff','#a7f3c4','#6d28d9'],claro:['#6d28d9','#059669','#a78bfa','#34d399','#3b0764']};
/* Etapas: una paleta propia, con un color fijo por etapa y bien distintos entre sí (sin rojo: es el del límite) */
const ETAPAS={oscuro:{validar:'#38bdf8',actualizar:'#3ddc84',evaluar:'#fbbf24',predecir:'#9b5cff',reportar:'#e879f9'},
 claro:{validar:'#0284c7',actualizar:'#059669',evaluar:'#d97706',predecir:'#6d28d9',reportar:'#c026d3'}};
let TEMA='oscuro';
const pal=()=>PALS[TEMA],col=e=>pal()[Math.max(0,EST.indexOf(e))%4];
const css=v=>getComputedStyle(document.body).getPropertyValue(v).trim();
/* La ganancia va primero: es con lo que se decide. El AUC queda como referencia */
const METR={ganancia_usada:{t:'Ganancia con el N enviado (millones de $)',f:v=>nf(v,1)},corte_n:{t:'Corte N (clientes a enviar)',f:fmt},auc:{t:'AUC',f:v=>nf(v,4)}};
const meses=[...new Set(D.metricas.map(r=>r.mes_curva))].sort();
const get=(e,m)=>D.metricas.find(r=>r.estrategia===e&&r.mes_curva===m);
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const $=id=>document.getElementById(id);
const desc=(a,b)=>a<b?1:a>b?-1:0;
const pt=c=>`<span class="pt" style="background:${c}"></span>`;
const tip=$('tip');
let metric='ganancia_usada',oculta={};
function verTip(ev,h){tip.innerHTML=h;tip.style.display='block';tip.style.left=Math.min(ev.clientX+14,innerWidth-tip.offsetWidth-10)+'px';tip.style.top=ev.clientY+14+'px'}
const fila=(c,n,v)=>`<br><span style="color:${c}">●</span> ${esc(n)}: ${v}`;
function tab(n){for(const i of [1,2,4,5]){$('p'+i).style.display=i===n?'block':'none';$('t'+i).className=i===n?'on':''}}
const enCalent=c=>!c||c.modelo_output.includes(' + ');

/* ---- Filtro de meses: un rango de corridas (desde, hasta). Todo el rango = la evolución completa;
   desde = hasta = una sola corrida (los gráficos pasan a barras). U es la corrida "hasta": de ella
   salen el resumen, los avisos y la calidad de datos. Las curvas van dos meses atrás (MD a MC) ---- */
const CO=D.corridas.slice().sort((a,b)=>a.mes<b.mes?-1:1);
let DESDE=null,HASTA=null,U=null,UP=null,MC=null,MD=null;
const todos=()=>!CO.length||(DESDE===CO[0].mes&&HASTA===CO[CO.length-1].mes);
const solo=()=>!!U&&DESDE===HASTA;
const enR=m=>todos()||(m>=DESDE&&m<=HASTA);
const enC=m=>todos()||(m>=MD&&m<=MC);
const sumarMes=(m,k)=>{let y=+m.slice(0,4),i=+m.slice(5,7)-1+k;y+=Math.floor(i/12);i=((i%12)+12)%12;return y+'-'+String(i+1).padStart(2,'0')};
const valDe=m=>D.validaciones.find(v=>v.mes===m);
function rango(d,h){
 if(d==='todos'){DESDE=CO.length?CO[0].mes:null;HASTA=CO.length?CO[CO.length-1].mes:null}
 else{if(d)DESDE=d;if(h)HASTA=h;if(DESDE>HASTA){if(d)HASTA=DESDE;else DESDE=HASTA}}
 render();
}
function fijarMes(){
 if(!DESDE&&CO.length){DESDE=CO[0].mes;HASTA=CO[CO.length-1].mes}
 const i=CO.findIndex(r=>r.mes===HASTA),ult=CO[CO.length-1];
 U=CO[i]||null;UP=i>0?CO[i-1]:null;
 const ajustar=m=>meses.includes(m)?m:(meses.filter(x=>x<=m).pop()||meses[0]);
 MC=U?ajustar(sumarMes(U.mes,-2)):meses[meses.length-1];
 MD=DESDE?ajustar(sumarMes(DESDE,-2)):meses[0];
 $('sub').textContent=!U?'Sin corridas todavía':todos()?'Última corrida: '+lab(U.mes):solo()?'Corrida de '+lab(U.mes)+' · la última es '+lab(ult.mes):'Corridas de '+lab(DESDE)+' a '+lab(HASTA)+' · la última es '+lab(ult.mes);
 $('fnota').textContent=!U?'':solo()?'Todo es de la corrida de '+lab(U.mes)+': la curva que se evaluó en ella es la de '+lab(MC)+'.'
  :todos()?'Evolución de todas las corridas. Para ver un solo mes, elegilo en Desde y en Hasta.'
  :'Evolución de '+lab(DESDE)+' a '+lab(HASTA)+' (curvas de '+lab(MD)+' a '+lab(MC)+'). Resumen, avisos y calidad de datos: '+lab(HASTA)+'.';
 const op=CO.map(r=>`<option value="${r.mes}">${lab(r.mes)}</option>`).join('');
 $('fdesde').innerHTML=op;$('fhasta').innerHTML=op;$('fdesde').value=DESDE;$('fhasta').value=HASTA;
 $('ftodos').className=todos()?'on':'';
 const av=U?D.avisos.filter(a=>a.mes===U.mes).map(a=>a.texto):[];
 $('alerta').innerHTML=av.length?'<div class="alert">⚠ Avisos de la corrida de '+lab(U.mes)+':<br>'+av.map(esc).join('<br>')+'</div>':'';
 if(cmeses.includes(MC))cm=MC;
}

/* ---- Resumen de la corrida, en palabras ---- */
function resumen(){
 if(!U){$('resumen').innerHTML='';return}
 const it=(cl,t)=>`<li><i class="pt ${cl}"></i>${t}</li>`,L=[],c=U.modelo_output,mg=nf(D.margen*100,0)+'%';
 if(enCalent(U))L.push(it('vio','Calentamiento de 2019: las estrategias todavía no compiten.'));
 else{
  const verbo=enCalent(UP)?'arranca como campeona':UP.modelo_output===c?'sigue campeona':'pasa a ser campeona (antes '+esc(UP.modelo_output)+')';
  /* La misma cuenta que evaluar.py: retadora contra campeón anterior, sobre la ganancia del
     campeón anterior (así el % coincide con el del log) */
  const mc=MC,ant=enCalent(UP)?c:UP.modelo_output,ga=get(ant,mc),pc2=(a,b)=>nf(100*(a/b-1),1)+'%';
  let t=`<b>${esc(c)}</b> ${verbo}`;
  if(ga&&c!==ant&&get(c,mc))t+=`: superó a ${esc(ant)} por <b>${pc2(get(c,mc).ganancia,ga.ganancia)}</b> en la curva de ${lab(mc)}, más que el margen de ${mg}.`;
  else{const otras=EST.filter(e=>e!==ant&&get(e,mc));
   if(ga&&otras.length){const o=otras.reduce((a,b)=>get(b,mc).ganancia>get(a,mc).ganancia?b:a),d=get(o,mc).ganancia/ga.ganancia-1;
    t+=d>0?`: ${esc(o)} la supera por <b>${pc2(get(o,mc).ganancia,ga.ganancia)}</b> en la curva de ${lab(mc)}, sin pasar el margen de ${mg}.`
          :`: la mejor retadora, ${esc(o)}, queda a <b>${pc2(get(o,mc).ganancia,ga.ganancia)}</b> en la curva de ${lab(mc)} (para pasar necesita más de ${mg}).`}
   else t+='.'}
  L.push(it('vio',t));
 }
 if(U.n_enviado!=null)L.push(it('ver',`Se envían <b>${fmt(U.n_enviado)}</b> clientes.`));
 const V=valDe(U.mes);
 if(V){
  const r=V.rotas,s=r.length>1?'s':'',falt=V.faltantes.length?V.faltantes.length+' columna(s) faltante(s)':'';
  /* Hasta 5 se nombran; más, solo la cantidad (la lista está en Calidad de datos) */
  const cuales=r.length<=5?' ('+r.map(x=>esc(x.variable)).join(', ')+')':' (el detalle, en Calidad de datos)';
  L.push(r.length?it('rojo',`<b>${r.length}</b> variable${s} rota${s} neutralizada${s}${cuales}${falt?' y '+falt:''}.`)
                 :it(falt?'ambar':'ver','Datos sin variables rotas'+(falt?', pero con '+falt:'')+'.'));
 }
 const T=D.tiempos.filter(t=>t.mes===U.mes);
 if(T.length){const m=T.reduce((a,t)=>a+t.segundos,0)/60;
  L.push(it(m>D.limite?'rojo':m>.8*D.limite?'ambar':'ver',`La corrida tardó <b>${nf(m,1)} min</b> de los ${D.limite} permitidos (sin contar reportar).`))}
 $('resumen').innerHTML=`<div class="card res"><div class="res-t">Resumen de la corrida de ${lab(U.mes)}</div><ul>${L.join('')}</ul></div>`;
}

/* ---- Indicadores: valor, variación contra el anterior y tendencia ---- */
function spark(vs,c){vs=vs.filter(v=>v!=null);if(vs.length<2)return '';
 const w=120,h=30,lo=Math.min(...vs),hi=Math.max(...vs),r=hi-lo||1,X=i=>3+i*(w-6)/(vs.length-1),Y=v=>h-4-(v-lo)/r*(h-8);
 return `<svg class="sp" viewBox="0 0 ${w} ${h}"><polyline fill="none" stroke="${c}" stroke-width="1.75" stroke-linejoin="round" points="${vs.map((v,i)=>X(i)+','+Y(v)).join(' ')}"/><circle cx="${X(vs.length-1)}" cy="${Y(vs[vs.length-1])}" r="3" fill="${c}"/></svg>`}
function delta(a,b,modo,tipo){
 if(a==null||b==null||(tipo==='pct'&&!b))return '<span></span>';
 const d=tipo==='pct'?(a/b-1)*100:a-b;
 if(Math.abs(d)<1e-9)return '<span class="dl neu">= sin cambio</span>';
 return `<span class="dl ${modo==='neutro'?'neu':d>0?'up':'down'}">${d>0?'▲':'▼'} ${tipo==='pct'?nf(Math.abs(d),1)+'%':nf(Math.abs(d),4)}</span>`}
const chip=(t,v,extra,sub)=>`<div class="chip"><span class="mut">${t}</span><b>${v}</b>${extra?`<div class="cf">${extra}</div>`:''}${sub?`<div class="mut cs">${sub}</div>`:''}</div>`;
function chips(){
 let h='';
 if(U){
  const c=U.modelo_output,cal=enCalent(U);
  const sub=cal?'Calentamiento: todavía no compiten':enCalent(UP)?'Arranca como campeona':UP.modelo_output===c?'Sigue campeona':'Nueva campeona (antes '+esc(UP.modelo_output)+')';
  h+=chip('Modelo que generó el output · '+lab(U.mes),esc(c),'',sub);
  const pn=CO.filter(r=>r.n_enviado!=null&&enR(r.mes)&&r.mes<=U.mes);
  h+=chip('Clientes a enviar (corte N)',U.n_enviado==null?'–':fmt(U.n_enviado),
   (U.n_enviado!=null&&pn.length>1?delta(U.n_enviado,pn[pn.length-2].n_enviado,'neutro','pct'):'<span></span>')+spark(pn.map(r=>r.n_enviado),css('--mut')),'contra la corrida anterior');
  if(!cal){const gs=meses.filter(m=>m<=MC&&enC(m)).map(m=>get(c,m)).filter(r=>r&&r.ganancia_usada!=null),u=gs[gs.length-1],a=gs[gs.length-2];
   if(u)h+=chip('Ganancia efectiva de '+esc(c)+' · en '+lab(u.mes_curva)+', calculada en '+lab(sumarMes(u.mes_curva,2)),nf(u.ganancia_usada,1)+' M',
    (a?delta(u.ganancia_usada,a.ganancia_usada,'bueno','pct'):'<span></span>')+spark(gs.map(r=>r.ganancia_usada),col(c)),'millones de $, con el N enviado, contra la curva anterior')}
 }
 EST.forEach(e=>{const gs=meses.filter(m=>m<=MC&&enC(m)).map(m=>get(e,m)).filter(Boolean),u=gs[gs.length-1],a=gs[gs.length-2];
  if(u)h+=chip('AUC '+esc(e)+' · curva de '+lab(u.mes_curva),nf(u.auc,4),(a?delta(u.auc,a.auc,'bueno','pts'):'<span></span>')+spark(gs.map(r=>r.auc),col(e)),'contra la curva anterior')});
 $('chips').innerHTML=h;
}
function tablaMetricas(){
 $('tabla').innerHTML='<tr><th>Curva de</th><th>Estrategia</th><th>AUC</th><th>Ganancia (millones de $)</th><th>Corte N</th></tr>'+
  D.metricas.filter(r=>enC(r.mes_curva)).sort((a,b)=>desc(a.mes_curva,b.mes_curva)||(a.estrategia<b.estrategia?-1:1)).map(r=>`<tr><td>${lab(r.mes_curva)}</td><td>${pt(col(r.estrategia))}${esc(r.estrategia)}</td><td>${nf(r.auc,4)}</td><td>${nf(r.ganancia,1)}</td><td>${fmt(r.corte_n)}</td></tr>`).join('');
}

/* ---- Gráfico de líneas: keys = meses (yyyy-mm), series = [{n,c,v:[...],d,k}], f = formato,
        op = {yt: título del eje, hl: líneas de referencia, pre: prefijo del tooltip, sinLey, rot, cero: escala simétrica con el 0 en el medio,
        sel: el mes que corresponde a la corrida elegida}. Con un solo mes en el filtro, el mismo
        gráfico pasa a barras con los valores de op.sel ---- */
const W=760,ML=64,MR=100,MT=30;
/* Escala con marcas redondas (1, 2, 2,5 o 5 por una potencia de 10) que cubre de lo a hi, con
   unas 4 divisiones. Devuelve los extremos ya redondeados y las marcas */
function escala(lo,hi,div){
 const crudo=(hi-lo)/(div||4)||1,p=Math.pow(10,Math.floor(Math.log10(crudo))),r=crudo/p;
 const paso=(r<=1?1:r<=2?2:r<=2.5?2.5:r<=5?5:10)*p,a=Math.floor(lo/paso+1e-9)*paso,b=Math.ceil(hi/paso-1e-9)*paso,t=[];
 for(let v=a;v<=b+paso/2;v+=paso)t.push(+v.toFixed(10));
 return {lo:a,hi:b,t};
}
function leyenda(s,series){
 let L=s.previousElementSibling;
 if(!L||!L.classList.contains('ley')){L=document.createElement('div');L.className='ley';s.before(L)}
 L.innerHTML=series.length<2?'':series.map(o=>`<span><svg viewBox="0 0 22 10"><line x1="1" x2="21" y1="5" y2="5" stroke="${o.c}" stroke-width="2.5" stroke-dasharray="${o.d||''}"/></svg>${esc(o.n)}</span>`).join('');
}
/* Rótulos directos al final de cada línea, separados para que no se pisen */
function rotulos(items,x,abajo){
 items.sort((a,b)=>a.y-b.y);
 for(let i=1;i<items.length;i++)if(items[i].y-items[i-1].y<14)items[i].y=items[i-1].y+14;
 const ex=items.length?items[items.length-1].y-abajo:0;if(ex>0)items.forEach(o=>o.y-=ex);
 return items.map(o=>`<circle cx="${x+8}" cy="${o.y}" r="3.5" fill="${o.c}"/><text x="${x+15}" y="${o.y+4}" font-size="11.5" fill="currentColor">${esc(o.t)}</text>`).join('');
}
const ejeY=(t)=>t?`<text x="${ML-58}" y="14" font-size="11" fill="currentColor" opacity=".65">${esc(t)}</text>`:'';
function lc(id,keys,series,f,op){
 const s=$(id);op=op||{};
 if(op.en){const ix=keys.map((k,i)=>i).filter(i=>op.en(keys[i]));keys=ix.map(i=>keys[i]);series=series.map(o=>({...o,v:ix.map(i=>o.v[i])}))}
 const barras=solo()&&op.sel!==undefined;
 s._c={keys,xs:keys.map(lab),series,f,op,hv:null,barras};
 if(!op.sinLey)leyenda(s,barras?[]:series);
 if(!s._on){s._on=1;
  s.addEventListener('pointermove',ev=>{const c=s._c,n=c.xs.length;if(!n||c.barras)return;
   const r=s.getBoundingClientRect(),x=(ev.clientX-r.left)/r.width*W;
   c.hv=n>1?Math.max(0,Math.min(n-1,Math.round((x-ML)/((W-ML-MR)/(n-1))))):0;dibLc(s);
   verTip(ev,'<b>'+(c.op.pre||'')+c.xs[c.hv]+'</b>'+c.series.filter(o=>o.v[c.hv]!=null).map(o=>fila(o.c,o.n,c.f(o.v[c.hv]))).join(''))});
  s.addEventListener('pointerleave',()=>{s._c.hv=null;tip.style.display='none';dibLc(s)});
 }
 dibLc(s);
}
function dibLc(s){
 if(s._c.barras)return dibBarras(s);
 const {xs,series,f,op,hv}=s._c,H=s.viewBox.baseVal.height,MB=34;let h='';
 const vals=series.flatMap(o=>o.v.filter(x=>x!=null)).concat((op.hl||[]).map(l=>l.v));
 if(!vals.length||!xs.length){s.innerHTML=`<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="currentColor" opacity=".6">Sin datos para mostrar</text>`;return}
 let lo=Math.min(...vals),hi=Math.max(...vals);if(lo===hi){lo-=1;hi+=1}
 const positivos=lo>=0;
 if(op.cero){const m=Math.max(Math.abs(lo),Math.abs(hi))||1;lo=-m;hi=m}   /* escala simétrica: el 0 queda en la línea del medio */
 const p=(hi-lo)*.05;lo-=p;hi+=p;
 if(positivos&&!op.cero&&lo<0)lo=0;   /* si todo es positivo, el eje no baja de 0 */
 const esc_=escala(lo,hi);lo=esc_.lo;hi=esc_.hi;
 const n=xs.length,X=i=>ML+(n>1?i*(W-ML-MR)/(n-1):(W-ML-MR)/2),Y=v=>MT+(hi-v)*(H-MT-MB)/(hi-lo);
 h+=ejeY(op.yt);
 esc_.t.forEach(v=>{
  h+=`<line x1="${ML}" x2="${W-MR}" y1="${Y(v)}" y2="${Y(v)}" stroke="currentColor" opacity="${op.cero&&Math.abs(v)<1e-9?.5:.12}"/><text x="${ML-6}" y="${Y(v)+4}" text-anchor="end" font-size="11" fill="currentColor" opacity=".7">${f(v)}</text>`});
 const paso=Math.ceil(n/10);
 xs.forEach((x,i)=>{if(i%paso===0)h+=`<text x="${X(i)}" y="${H-10}" text-anchor="middle" font-size="11" fill="currentColor" opacity=".7">${x}</text>`});
 (op.hl||[]).forEach(l=>h+=`<line x1="${ML}" x2="${W-MR}" y1="${Y(l.v)}" y2="${Y(l.v)}" stroke="${l.c}" stroke-dasharray="5 4"/><text x="${W-MR}" y="${Y(l.v)-5}" text-anchor="end" font-size="11" fill="currentColor" opacity=".8">${l.t}</text>`);
 if(hv!==null)h+=`<line x1="${X(hv)}" x2="${X(hv)}" y1="${MT}" y2="${H-MB}" stroke="currentColor" opacity=".3"/>`;
 series.forEach(o=>{const pts=o.v.map((y,i)=>[i,y]).filter(a=>a[1]!=null);
  h+=`<polyline fill="none" stroke="${o.c}" stroke-width="2.5" stroke-linejoin="round" stroke-dasharray="${o.d||''}" points="${pts.map(a=>X(a[0])+','+Y(a[1])).join(' ')}"/>`;
  pts.forEach(a=>h+=`<circle cx="${X(a[0])}" cy="${Y(a[1])}" r="${a[0]===hv?6:3.5}" fill="${o.c}"/>`)});
 if(op.rot!==undefined?op.rot:series.length<=4)
  h+=rotulos(series.map(o=>{let k=o.v.length-1;while(k>=0&&o.v[k]==null)k--;return k<0?null:{y:Y(o.v[k]),t:o.k||o.n,c:o.c}}).filter(Boolean),W-MR,H-MB);
 s.innerHTML=h;
}

/* Barras horizontales: el valor de cada serie en el mes elegido, con las líneas de referencia */
function dibBarras(s){
 const {keys,series,f,op}=s._c,H=s.viewBox.baseVal.height,i=keys.indexOf(op.sel);let h='';
 const it=i<0?[]:series.filter(o=>o.v[i]!=null).map(o=>({n:o.n,c:o.c,v:o.v[i],d:o.d}));
 if(!it.length){s.innerHTML=`<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="currentColor" opacity=".6">Sin datos para ${lab(op.sel)}</text>`;return}
 const LB=170,x1=W-110,vals=it.map(o=>o.v).concat((op.hl||[]).map(l=>l.v));
 let lo=Math.min(0,...vals),hi=Math.max(0,...vals);const p=(hi-lo)*.06||1;if(lo<0)lo-=p;hi+=p;
 const X=v=>LB+(v-lo)/(hi-lo)*(x1-LB),zona=H-MT-40,fil=Math.min(42,zona/it.length),alto=Math.min(24,fil*.62),y0=MT+22+(zona-fil*it.length)/2;
 h+=ejeY((op.yt?op.yt+' · ':'')+(op.pre||'')+lab(op.sel));
 h+=`<line x1="${X(0)}" x2="${X(0)}" y1="${MT+12}" y2="${H-12}" stroke="currentColor" opacity=".35"/>`;
 (op.hl||[]).forEach(l=>h+=`<line x1="${X(l.v)}" x2="${X(l.v)}" y1="${MT+12}" y2="${H-12}" stroke="${l.c}" stroke-dasharray="5 4"/><text x="${X(l.v)}" y="${MT+6}" text-anchor="middle" font-size="11" fill="currentColor" opacity=".8">${l.t}</text>`);
 it.forEach((o,j)=>{const y=y0+j*fil,a=Math.min(X(0),X(o.v)),b=Math.abs(X(o.v)-X(0));
  h+=`<text x="${LB-12}" y="${y+alto/2+4}" text-anchor="end" font-size="12" fill="currentColor">${esc(o.n)}</text>`;
  h+=`<rect x="${a}" y="${y}" width="${Math.max(b,1.5)}" height="${alto}" rx="4" fill="${o.c}" fill-opacity="${o.d?.55:1}"/>`;
  h+=`<text x="${o.v<0?a-6:a+b+6}" y="${y+alto/2+4}" text-anchor="${o.v<0?'end':'start'}" font-size="12" font-weight="600" fill="currentColor">${f(o.v)}</text>`});
 s.innerHTML=h;
}

/* ---- Pestaña 1: modelos ---- */
function ui(){
 $('btns').innerHTML=Object.keys(METR).map(k=>`<button class="${k===metric?'on':''}" onclick="metric='${k}';ui()">${METR[k].t}</button>`).join('')+
  EST.map(e=>`<button style="${oculta[e]?'opacity:.4':''}" onclick="oculta['${e}']=!oculta['${e}'];ui()">${pt(col(e))}Estrategia ${esc(e)}</button>`).join('');
 $('nota1').textContent=solo()?'Valores de la curva de '+lab(MC)+', la que se evaluó en la corrida de '+lab(U.mes)+'.':'Cada punto es la curva de ese mes, que se conoce dos meses después. Pasá el mouse para ver los valores.';
 lc('chart',meses,EST.filter(e=>!oculta[e]).map(e=>{
   const v=meses.map(m=>{const r=get(e,m);return r?r[metric]:null}),u=v.filter(x=>x!=null).pop();
   return {n:e,c:col(e),v,k:u==null?e:e+' '+METR[metric].f(u)}}),
  METR[metric].f,{yt:METR[metric].t,pre:'Curva de ',sinLey:1,sel:MC,en:enC});
}
const CV=D.curvas,cmeses=[...new Set(CV.map(r=>r.mes_curva))].sort();
let cm=cmeses[cmeses.length-1],zoom=20000,chov=null,cxmax=1;
const sv2=$('cchart');
function curva(){
 const cs=cmeses.filter(enC),lista=cs.length?cs:cmeses;
 if(!lista.includes(cm))cm=lista[lista.length-1];
 $('cbtns').innerHTML='Curva de <select onchange="cm=this.value;curva()">'+lista.map(m=>`<option value="${m}"${m===cm?' selected':''}>${lab(m)}</option>`).join('')+'</select> &nbsp; Ver hasta: '+
  [10000,20000,50000,0].map(z=>`<button class="${z===zoom?'on':''}" onclick="zoom=${z};curva()">${z?fmt(z)+' clientes':'todos'}</button>`).join('');
 drawCurva();
}
function drawCurva(){
 const rs=CV.filter(r=>r.mes_curva===cm),H=320,MB=46;let h='';
 if(!rs.length){sv2.innerHTML='<text x="380" y="160" text-anchor="middle" fill="currentColor" opacity=".6">Sin curvas para mostrar</text>';return}
 /* Los N que se marcan: el corte de cada estrategia y el N con que de verdad se mandó ese mes (el
    que se decidió en el mes de la curva, al predecir: el del campeón; en el calentamiento no hay
    campeón y es el de cada estrategia, porque cada una mandó el suyo). El N óptimo sale de la
    curva y el enviado, de la corrida de ese mes: no tienen por qué coincidir.
    Sus rótulos van en una franja arriba de las curvas */
 const ce=CO.find(r=>r.mes===cm);
 const env=!ce?[]:!enCalent(ce)?[{x:ce.n_enviado,t:'N enviado ('+ce.modelo_output+') = '}]
  :Object.entries(ce.n_envios||{}).sort().map(([e,n])=>({x:n,t:'N enviado ('+e+') = '}));
 const marcas=rs.map(r=>({x:(get(r.estrategia,cm)||{}).corte_n,c:col(r.estrategia),t:'N óptimo '+r.estrategia+' = '})).concat(
  env.map(m=>({...m,c:css('--rojo'),w:1.5}))).filter(m=>m.x!=null);
 leyenda(sv2,rs.map(r=>({n:'Estrategia '+r.estrategia,c:col(r.estrategia)})));
 /* El zoom nunca deja afuera un N marcado: llega por lo menos hasta el mayor N más un 20% */
 const total=Math.max(...rs.map(r=>r.n[r.n.length-1]));
 const xmax=cxmax=zoom?Math.min(total,Math.max(zoom,1.2*Math.max(0,...marcas.map(m=>m.x)))):total;
 const pts=rs.map(r=>({e:r.estrategia,p:r.n.map((x,i)=>[x,r.g[i]]).filter(a=>a[0]<=xmax)}));
 const ys=pts.flatMap(o=>o.p.map(a=>a[1]));
 let lo=Math.min(0,...ys),hi=Math.max(0,...ys);const pad=(hi-lo)*.04||1;
 const ey=escala(lo<0?lo-pad:0,hi+pad);lo=ey.lo;hi=ey.hi;
 const ex=escala(0,xmax).t.filter(v=>v<=xmax);
 const X=v=>ML+v/xmax*(W-ML-MR);
 /* Rótulos de los N: cada uno centrado sobre su línea (corrido hacia adentro si no entra), en el
    primer renglón donde no pisa a otro. Los renglones arrancan debajo del título del eje (R0) y
    las curvas, debajo de los renglones */
 const RE=16,filas=[],rot=marcas.filter(m=>m.x<=xmax).map(m=>({...m,s:m.t+fmt(m.x)})).sort((a,b)=>a.x-b.x);
 rot.forEach(m=>{const w=m.s.length*6.8+10;m.cx=Math.min(Math.max(X(m.x),ML+w/2),W-6-w/2);
  let f=filas.findIndex(fin=>fin<=m.cx-w/2);if(f<0){f=filas.length;filas.push(0)}filas[f]=m.cx+w/2;m.f=f});
 const R0=20,MTc=Math.max(MT,R0+8+RE*filas.length),Y=v=>MTc+(hi-v)*(H-MTc-MB)/(hi-lo);
 h+=ejeY('Ganancia acumulada (millones de $)');
 ey.t.forEach(v=>h+=`<line x1="${ML}" x2="${W-MR}" y1="${Y(v)}" y2="${Y(v)}" stroke="currentColor" opacity=".12"/><text x="${ML-6}" y="${Y(v)+4}" text-anchor="end" font-size="11" fill="currentColor" opacity=".7">${nf(v,0)} M</text>`);
 ex.forEach(xv=>h+=`<text x="${X(xv)}" y="${H-MB+18}" text-anchor="middle" font-size="11" fill="currentColor" opacity=".7">${fmt(xv)}</text>`);
 h+=`<text x="${(ML+W-MR)/2}" y="${H-4}" text-anchor="middle" font-size="11" fill="currentColor" opacity=".65">Clientes enviados (ordenados por probabilidad)</text>`;
 h+=`<line x1="${ML}" x2="${W-MR}" y1="${Y(0)}" y2="${Y(0)}" stroke="currentColor" opacity=".5"/>`;
 if(chov!==null)h+=`<line x1="${X(chov)}" x2="${X(chov)}" y1="${MTc}" y2="${H-MB}" stroke="currentColor" opacity=".3"/>`;
 pts.forEach(o=>h+=`<polyline fill="none" stroke="${col(o.e)}" stroke-width="2.5" stroke-linejoin="round" points="${o.p.map(a=>X(a[0])+','+Y(a[1])).join(' ')}"/>`);
 /* Cada N: su línea punteada desde su rótulo hasta el eje, una marquita sobre el eje y el rótulo,
    con un halo del color del fondo para que se lea encima de cualquier cosa */
 rot.forEach(m=>{const yt=R0+RE*(m.f+1);
  h+=`<line x1="${X(m.x)}" x2="${X(m.x)}" y1="${yt+4}" y2="${H-MB}" stroke="${m.c}" stroke-width="${m.w||1}" stroke-dasharray="5 4"/><path d="M${X(m.x)-5},${H-MB+7} L${X(m.x)+5},${H-MB+7} L${X(m.x)},${H-MB} Z" fill="${m.c}"/>`});
 rot.forEach(m=>h+=`<text x="${m.cx}" y="${R0+RE*(m.f+1)}" text-anchor="middle" font-size="12" font-weight="600" fill="${m.c}" stroke="${css('--card')}" stroke-width="4" stroke-linejoin="round" paint-order="stroke">${esc(m.s)}</text>`);
 sv2.innerHTML=h;sv2._pts=pts;
}
sv2.addEventListener('pointermove',ev=>{const r=sv2.getBoundingClientRect(),pts=sv2._pts;if(!pts)return;
 chov=Math.max(0,Math.min(cxmax,(((ev.clientX-r.left)/r.width*W)-ML)/(W-ML-MR)*cxmax));drawCurva();
 verTip(ev,'<b>Enviando ~'+fmt(chov)+' clientes</b>'+pts.filter(o=>o.p.length).map(o=>{const a=o.p.reduce((b,c)=>Math.abs(c[0]-chov)<Math.abs(b[0]-chov)?c:b);
  return fila(col(o.e),o.e,nf(a[1],1)+' M')}).join(''))});
sv2.addEventListener('pointerleave',()=>{chov=null;tip.style.display='none';drawCurva()});
function brecha(){
 /* Cada retadora contra la campeona de la corrida elegida (en el calentamiento, contra la
    primera estrategia): así la única línea que importa es la del +margen */
 const cal=!U||enCalent(U),ref=cal?EST[0]:U.modelo_output,mg=nf(D.margen*100,1);
 lc('gchart',meses,EST.filter(e=>e!==ref).map(e=>({n:e+' vs '+ref,c:col(e),v:meses.map(m=>{const a=get(ref,m),b=get(e,m);return a&&b&&a.ganancia?(b.ganancia/a.ganancia-1)*100:null})})),
  v=>nf(v,1)+'%',{yt:'Diferencia de ganancia contra '+ref+' (%)',pre:'Curva de ',sel:MC,en:enC,cero:1,hl:[{v:D.margen*100,c:css('--rojo'),t:'margen +'+mg+'%'}]});
 $('gnota').textContent=cal?'Ganancia de cada estrategia contra la de '+ref+', cada una en su N. Todavía no compiten: en el calentamiento no hay campeona.'
  :'Ganancia de cada retadora contra la campeona ('+ref+'), cada una en su N. Si una retadora pasa la línea de +'+mg+'%, pasa a ser campeona: es la regla R1 + margen. Debajo de cero, la campeona va adelante.';
}

/* ---- Pestaña 2: calidad de datos del mes nuevo (lo que registró validar.py) y tasa de bajas ---- */
function calidad(){
 const p=$('p2a'),V=U?valDe(U.mes):null,C=D.cfg;
 lc('bchart',D.bajas.map(b=>b.mes),[{n:'BAJA+2',c:pal()[0],v:D.bajas.map(b=>b.baja2)},{n:'BAJA+1',c:pal()[1],v:D.bajas.map(b=>b.baja1),d:'5 4'}],v=>nf(v,2)+'%',{yt:'% de clientes del mes',sel:MC,en:enC});
 if(!V){p.innerHTML='<div class="card">No hay validación registrada para '+(U?'la corrida de '+lab(U.mes)+(enCalent(U)?' (es del calentamiento)':''):'este mes')+'.</div>';return}
 const dalto=V.drift.filter(d=>d.nivel==='ALERTA'),pr=[];
 const dc=V.clientes!=null&&V.clientes_prev?V.clientes/V.clientes_prev-1:null;
 if(V.rotas.length)pr.push(V.rotas.length+' variable(s) rota(s)');
 if(V.faltantes.length)pr.push(V.faltantes.length+' columna(s) faltante(s)');
 if(V.tipos.length)pr.push(V.tipos.length+' tipo(s) incorrecto(s)');
 if(V.caida!=null)pr.push('caída de clientes de '+nf(V.caida*100,1)+'%');
 let h=pr.length?`<div class="alert">⚠ ${lab(V.mes)}: ${pr.join(' · ')}. Las variables rotas se neutralizan (NA) antes de calcular los features.</div>`:`<div class="ok">✔ ${lab(V.mes)}: no hay variables rotas ni columnas faltantes.</div>`;
 h+='<div class="chips">'+chip('Mes nuevo',lab(V.mes))+chip('Clientes',V.clientes==null?'–':fmt(V.clientes),dc==null?'':delta(V.clientes,V.clientes_prev,'neutro','pct'),dc==null?'':'contra el mes anterior')+
  chip('Variables rotas',V.rotas.length)+chip('Drift alerta / info',dalto.length+' / '+(V.drift.length-dalto.length))+chip('Columnas faltantes',V.faltantes.length)+'</div>';
 h+='<div class="card tw"><h2>Variables rotas</h2>'+(V.rotas.length?'<table><tr><th>Variable</th><th>Detalle</th><th>Se neutraliza</th></tr>'+
  V.rotas.map(v=>`<tr><td>${esc(v.variable)}</td><td style="text-align:left">${esc(v.detalle)}</td><td><span class="bd r">${v.neutraliza?'sí':'no'}</span></td></tr>`).join('')+'</table>':'<span class="mut">Ninguna.</span>')+'</div>';
 h+='<div class="card tw"><h2>Drift: cuánto cambió cada variable respecto de 2019 (PSI)</h2><div class="mut" style="margin-bottom:6px">Solo se registran las variables con PSI desde '+nf(C.psi_info,2)+' (info); desde '+nf(C.psi_alerta,2)+' es alerta. Se muestran las 15 con más drift.</div>'+
  (V.drift.length?'<table><tr><th>Variable</th><th>PSI</th><th></th><th>Nivel</th></tr>'+V.drift.slice(0,15).map(v=>{const al=v.nivel==='ALERTA';
   return `<tr><td>${esc(v.variable)}</td><td>${nf(v.psi,3)}</td><td><span class="bar"><i style="width:${Math.min(100,v.psi/0.5*100)}%;background:var(${al?'--rojo':'--ambar'})"></i></span></td><td><span class="bd ${al?'r':'a'}">${v.nivel}</span></td></tr>`}).join('')+'</table>':'<span class="mut">Ninguna superó el umbral.</span>')+'</div>';
 const li=(t,a,b)=>`<div style="margin:4px 0"><span class="bd ${b}">${t}</span> ${a.length?a.map(esc).join(', '):'<span class="mut">ninguna</span>'}</div>`;
 h+='<div class="card"><h2>Columnas</h2>'+li('ALERTA · faltantes',V.faltantes,'r')+li('ALERTA · tipo incorrecto',V.tipos,'r')+li('INFO · sobrantes',V.sobrantes,'a')+'</div>';
 p.innerHTML=h;
}

/* ---- Pestaña 4: operación ---- */
function oper(){
 const T=D.tiempos,tm=[...new Set(T.map(r=>r.mes))].sort();
 const ET=['validar','actualizar','evaluar','predecir','reportar'].filter(e=>T.some(r=>r.etapa===e));
 const seg=(e,m)=>{const r=T.find(r=>r.etapa===e&&r.mes===m);return r?r.segundos/60:null};
 const S=ET.map(e=>({n:e,c:ETAPAS[TEMA][e],v:tm.map(m=>seg(e,m))}));
 S.push({n:'total',c:css('--txt'),v:tm.map(m=>{const x=ET.map(e=>seg(e,m)).filter(v=>v!=null);return x.length?x.reduce((a,b)=>a+b,0):null})});
 lc('tchart',tm,S,v=>nf(v,1)+' min',{yt:'Minutos',sel:U?U.mes:undefined,en:enR,hl:[{v:D.limite,c:css('--rojo'),t:'límite '+D.limite+' min'}]});
 const RE=D.reentrenos.filter(r=>enR(r.mes));
 $('rtabla').innerHTML=RE.length?'<tr><th>Corrida</th><th>Estrategia</th><th>Meses de entrenamiento</th><th>Minutos</th></tr>'+
  RE.slice().sort((a,b)=>desc(a.mes,b.mes)).map(r=>`<tr><td>${lab(r.mes)}</td><td>${pt(col(r.estrategia))}${esc(r.estrategia)}</td><td>${esc(r.meses)}</td><td>${nf(r.segundos/60,1)}</td></tr>`).join(''):'<tr><td>'+(todos()?'Todavía no hubo reentrenamientos.':'No hubo reentrenamientos en estas corridas.')+'</td></tr>';
}

/* ---- Tema: oscuro o claro (se recuerda en el navegador) ---- */
function render(){[fijarMes,resumen,chips,tablaMetricas,ui,curva,brecha,calidad,oper].forEach(f=>{try{f()}catch(e){console.error(f.name,e)}})}
function cambiarTema(t){
 TEMA=t||(TEMA==='oscuro'?'claro':'oscuro');
 document.body.classList.toggle('claro',TEMA==='claro');
 try{localStorage.setItem('tema_dashboard',TEMA)}catch(e){}
 $('tema').textContent=TEMA==='oscuro'?'☀ Fondo claro':'☾ Fondo oscuro';
 render();
}
let t0='oscuro';try{t0=localStorage.getItem('tema_dashboard')||'oscuro'}catch(e){}
cambiarTema(t0);
</script></body></html>"""
