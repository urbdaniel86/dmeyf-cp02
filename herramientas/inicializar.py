"""Construye el estado inicial a partir de 2019. Se corre una vez, o cuando cambian
las features o los modelos.

Antes de empezar: si ya hay meses de 2020 procesados, frena y pide correr
herramientas/resetear.py. inicializar escribe directo en la base (corrida=None) y no se
puede mezclar con meses que ya procesó correr_pipeline.

0. Dataset: asegurar_dataset() (funciones_comunes) lo descarga de url_dataset (config) a
   rutas.dataset_completo si no está (~700 MB) y lo convierte a parquet una sola vez
   (rutas.dataset_parquet), que se lee en segundos. Si ya existe, no repite nada: este
   script se corre cada vez que cambian las features o los modelos. En la VM, si el
   dataset ya está en el bucket, conviene copiarlo de ahí, que es más rápido.
1. Carga 201901-201912 del dataset completo en la base (crudo), con el mismo formato que
   validar.py les da a los meses de 2020: numero_de_cliente entero, foto_mes, las
   variables en float64 y en el orden de 2019, filas ordenadas por cliente. Si el formato
   difiere, las features de 2019 y de 2020 no coinciden. Arma la referencia de 2019 con
   validar.construir_referencia y la guarda con bd.guardar_referencia().
2. Calcula la clase de 201901-201910, de una sola vez, con calcular_clase (la de 201911 y
   201912 llega con 202001 y 202002; la etapa 2 no recalcula las que ya están).
3. Calcula las features de 201901-201912 con features.calcular (las mismas de
   actualizar.py).
4. Calentamiento de cada estrategia activa en config.yaml. Siempre hay 2 meses entre el
   último mes de train y el mes que se testea o predice; la ventana la da
   meses_entrenamiento() de cada modelo (A: 6 meses, B: 4):
   - Test de sep-19: entrena con los meses que terminan en jul-19 y predice sep-19:
     curva, métricas y corte de sep.
   - Predice nov-19: entrena con los meses que terminan en sep-19 y corta con el N de sep.
   - Test de oct-19: entrena hasta ago-19 y predice oct-19: curva, métricas y corte de
     oct. Son los meses de los experimentos, así que tiene que reproducir sus números
     (A 292,3 M · AUC 0,9232 · N 4.091; B 290,1 M · AUC 0,9240 · N 4.011).
   - Predice dic-19: entrena hasta oct-19 y corta con el N de oct. Estos modelos quedan
     vigentes para 2020.
   Deja lo mismo que las etapas del pipeline (ver CLAUDE.md, "Qué deja cada etapa"):
   - tabla metricas: los tests de sep-19 y oct-19, con medir_predicciones (como evaluar.py).
   - predicciones/<mes>.parquet de nov-19 y dic-19, para evaluarlas cuando lleguen 202001
     y 202002.
   - tabla decisiones: el corte de nov-19 y de dic-19 (campeon = False para todas, origen =
     el test de donde sale el N).
   El calentamiento es el mismo en fase 1 y en fase 2: nunca hay campeón. En fase 2,
   evaluar.py arranca con el de mayor ganancia en el test de oct-19 (campeon_inicial).
5. El calentamiento se guarda por estrategia, con una huella de su .py y de features.py en
   la tabla calentamientos (estrategia, huella_modelo, huella_features). Al volver a
   correr, la que no cambió se saltea, una nueva o modificada se rehace entera, y si
   cambian las features se rehacen todas. Las filas de una estrategia se reescriben con
   bd.reemplazar_en_tabla, sin duplicar ni tocar las de las otras.
6. Marca 201901-201912 como procesados y guarda todo como snapshot en estado_inicial/
   (bd.guardar_snapshot), incluidos los modelos entrenados.
7. Reporte del calentamiento: imprime en la terminal los tests de sep-19 y oct-19 de cada
   estrategia, el de oct-19 contra los experimentos, y los envíos de nov-19 y dic-19. Arma
   reportes/reporte_init.html con esas tablas, y los gráficos, los envíos y el formato del
   reporte del pipeline (reusa los bloques de pipeline/reportar.py). Solo lee el estado (las filas de
   inicializar, mes_corrida 0). Si falla, el estado inicial ya quedó guardado: se rehace con
   --solo-reporte. resetear.py borra reportes/, así que después de resetear también.

    python herramientas/inicializar.py
    python herramientas/inicializar.py --solo-reporte    # solo el paso 7, no toca el estado
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herramientas.funciones_comunes import (COL_CLASE, COL_CLIENTE, COL_MES, COL_PROB, RAIZ,
                                            armar_entrenamiento, asegurar_dataset, calcular_clase,
                                            campeon_inicial,
                                            cargar_config, cargar_modelo, medir_predicciones,
                                            ruta, sumar_meses)
from pipeline import features, reportar
from pipeline.base_datos import BaseDatos
from pipeline.validar import construir_referencia


def main():
    # En Windows, con la salida redirigida (| tee), Python no escribe en UTF-8 y los acentos
    # y los "·" salen rotos
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--solo-reporte', action='store_true',
                        help='solo arma el reporte del calentamiento, sin tocar el estado')
    args = parser.parse_args()

    cfg = cargar_config()
    bd = BaseDatos(cfg)
    if args.solo_reporte:
        reporte_init(bd, cfg)
        return
    desde, hasta = cfg['meses']['desarrollo']
    meses = [desde]
    while meses[-1] < hasta:
        meses.append(sumar_meses(meses[-1], 1))

    # Antes de empezar: no se mezcla con meses que ya procesó correr_pipeline
    posteriores = [m for m in bd.meses_procesados() if m > hasta]
    if posteriores:
        sys.exit(f'Ya hay meses procesados después de {hasta} ({posteriores[0]} a {posteriores[-1]}): '
                 'corré primero herramientas/resetear.py')

    # 0-2. Dataset, crudo, referencia y clase de 2019 (si ya están, se saltean)
    cargado = False
    if not _datos_listos(bd, meses):
        cargar_2019(bd, cfg, meses)
        cargado = True

    # 3. Features: se rehacen si se recargó el crudo, si faltan o si cambió features.py.
    # Si se rehacen, se rehacen también todos los calentamientos
    huella_features = huella(RAIZ / 'pipeline' / 'features.py')
    previas = bd.leer_tabla('calentamientos')
    if previas is not None:
        previas = previas[previas['estrategia'].isin(list(cfg['modelos']))]
    rehacer_features = (cargado
                        or not all(bd.existe_mes('features', m) for m in meses)
                        or (previas is not None and (previas['huella_features'] != huella_features).any()))
    if rehacer_features:
        calcular_features(bd, meses)

    # 4-5. Calentamiento de cada estrategia activa
    for e in cfg['modelos']:
        huella_modelo = huella(RAIZ / 'modelos' / f'modelo_{e.lower()}.py')
        if not rehacer_features and _calentada(previas, e, huella_modelo, huella_features):
            print(f'\n{e}: no cambió desde su último calentamiento, se saltea')
            continue
        calentar(e, bd, cfg, hasta)
        # La huella va al final: si se corta en el medio, la próxima vez se rehace entera
        bd.reemplazar_en_tabla('calentamientos',
                               pd.DataFrame([{'estrategia': e, 'huella_modelo': huella_modelo,
                                              'huella_features': huella_features}]),
                               'estrategia', e)

    # 6. 2019 queda procesado y se guarda el snapshot
    bd.marcar_procesados(meses)
    bd.guardar_snapshot()
    print(f'\nEstado inicial listo: {desde} a {hasta} procesados · snapshot en estado_inicial/')

    # 7. Reporte: si falla, el estado inicial ya quedó guardado
    try:
        reporte_init(bd, cfg)
    except Exception as e:   # noqa: BLE001 (un reporte roto no invalida el calentamiento)
        print(f'\nNo se pudo armar el reporte ({e}): '
              'rehacerlo con python herramientas/inicializar.py --solo-reporte')


# ------------------------------------------------------------------ pasos 0 a 3

def _datos_listos(bd, meses):
    """True si el crudo, la referencia y la clase de 2019 ya están en la base."""
    clases = bd.leer_tabla('clases')
    try:
        bd.leer_referencia()
    except FileNotFoundError:
        return False
    return (all(bd.existe_mes('crudo', m) for m in meses) and clases is not None
            and set(meses[:-2]) <= set(clases[COL_MES].unique()))


def cargar_2019(bd, cfg, meses):
    """Pasos 0 a 2: dataset, crudo de cada mes, referencia de 2019 y clase.

    Para la referencia hace falta todo 2019 junto en memoria (~2,5 GB, con picos de ~5 GB).
    """
    dataset = asegurar_dataset(cfg)
    print(f'\nCargando {meses[0]} a {meses[-1]} de {dataset.name}...')
    con = duckdb.connect()
    con.execute(f"""CREATE TABLE desarrollo AS SELECT * FROM read_parquet('{dataset.as_posix()}')
                    WHERE {COL_MES} BETWEEN {meses[0]} AND {meses[-1]}""")
    partes, clientes = [], {}
    for m in meses:
        # ORDER BY: duckdb no garantiza el orden, y LightGBM depende de él
        crudo = formatear(con.execute(f'SELECT * FROM desarrollo WHERE {COL_MES} = {m} '
                                      f'ORDER BY {COL_CLIENTE}').df(), m)
        bd.escribir_mes('crudo', m, crudo)
        partes.append(crudo)
        clientes[m] = crudo[COL_CLIENTE]
        print(f'  crudo {m}: {len(crudo):,} clientes')
    con.close()

    bd.guardar_referencia(construir_referencia(pd.concat(partes, ignore_index=True),
                                               cfg['validacion']['psi_bins']))
    del partes

    # Clase de cada mes con dos meses posteriores (201901 a 201910)
    for m in meses[:-2]:
        clase = calcular_clase(clientes[m], clientes[sumar_meses(m, 1)], clientes[sumar_meses(m, 2)])
        bd.reemplazar_en_tabla('clases', clase.assign(**{COL_MES: m}), COL_MES, m)
        cuenta = clase[COL_CLASE].value_counts()
        print(f'  clase {m}: {cuenta.get("BAJA+2", 0):,} BAJA+2, {cuenta.get("BAJA+1", 0):,} BAJA+1')


def formatear(df, mes):
    """El mes con el formato que validar.py les da a los de 2020: numero_de_cliente entero,
    foto_mes, las variables en float64 en el orden del dataset, ordenado por cliente. Si
    viniera la clase, se descarta.

    Se parece a validar._normalizar pero no es igual (validar además registra alertas y
    completa columnas faltantes), por eso no está en funciones_comunes. Si cambia el
    formato en uno, hay que cambiarlo en el otro.
    """
    variables = [c for c in df.columns if c not in (COL_CLIENTE, COL_MES, COL_CLASE)]
    salida = {COL_CLIENTE: df[COL_CLIENTE].astype('int64'), COL_MES: mes}
    salida.update({c: pd.to_numeric(df[c], errors='coerce').astype('float64') for c in variables})
    return (pd.DataFrame(salida, index=df.index)
            .sort_values(COL_CLIENTE, kind='stable').reset_index(drop=True))


def calcular_features(bd, meses):
    """Paso 3: las features de cada mes, con la misma función que usa actualizar.py."""
    print('\nFeatures:', flush=True)
    for m in meses:
        anteriores = {k: (bd.leer_mes('crudo', sumar_meses(m, -k))
                          if bd.existe_mes('crudo', sumar_meses(m, -k)) else None)
                      for k in features.ORDENES}
        bd.escribir_mes('features', m, features.calcular(bd.leer_mes('crudo', m), anteriores))
        print(f'  {m}', flush=True)


# ------------------------------------------------------------------ paso 4: calentamiento

def calentar(e, bd, cfg, hasta):
    """Tests de sep y oct, predicciones de nov y dic con el corte de su test. Los modelos
    de dic quedan vigentes para 2020."""
    print(f'\nCalentamiento de {e}:', flush=True)
    modelo = cargar_modelo(e)
    clases = bd.leer_tabla('clases')
    preds = [sumar_meses(hasta, -1), hasta]          # nov-19 y dic-19
    tests = [sumar_meses(p, -2) for p in preds]      # sep-19 y oct-19

    # Tests: entrena hasta dos meses antes y compara con la clase real
    metricas = []
    for test in tests:
        modelos, minutos = _entrenar(modelo, bd, sumar_meses(test, -2), f'test {test}')
        clase = clases.loc[clases[COL_MES] == test, [COL_CLIENTE, COL_CLASE]]
        m = medir_predicciones(_predecir(modelo, modelos, bd, test).merge(clase, on=COL_CLIENTE),
                               cfg)
        metricas.append({'mes': test, 'estrategia': e, **m})
        print(f'    {minutos:.1f} min · ganancia {m["ganancia_n"] / 1e6:,.1f} M · '
              f'AUC {m["auc"]:.4f} · N {m["n"]:,}', flush=True)

    # Predicciones: reentrena hasta dos meses antes y corta con el N de su test
    decisiones = []
    for pred, test, m in zip(preds, tests, metricas):
        modelos, minutos = _entrenar(modelo, bd, test, f'predicción {pred}')
        p = _predecir(modelo, modelos, bd, pred)
        _guardar_predicciones(bd, pred, e, p)
        decisiones.append({'mes': pred, 'estrategia': e, 'n_envios': m['n'], 'campeon': False,
                           'origen': f'test de {test}'})
        print(f'    {minutos:.1f} min · {len(p):,} clientes · envía {m["n"]:,} '
              f'(corte del test {test})', flush=True)

    bd.guardar_modelos(e, modelos)   # los de dic-19: los vigentes de 2020
    bd.reemplazar_en_tabla('metricas', pd.DataFrame(metricas), 'estrategia', e)
    bd.reemplazar_en_tabla('decisiones', pd.DataFrame(decisiones), 'estrategia', e)


def _entrenar(modelo, bd, ultimo_con_clase, para):
    """Entrena con los meses que terminan en ultimo_con_clase. Avisa antes de empezar (A
    tarda mucho) y devuelve los modelos y los minutos que tardó."""
    meses = modelo.meses_entrenamiento(ultimo_con_clase)
    print(f'  {para} · entrenando con {meses[0]}-{meses[-1]}...', flush=True)
    inicio = time.perf_counter()
    modelos = modelo.entrenar(armar_entrenamiento(bd, meses))
    return modelos, (time.perf_counter() - inicio) / 60


def _predecir(modelo, modelos, bd, mes):
    f = bd.leer_mes('features', mes)
    return pd.DataFrame({COL_CLIENTE: f[COL_CLIENTE].to_numpy(), COL_PROB: modelo.predecir(modelos, f)})


def _guardar_predicciones(bd, mes, e, p):
    """Reemplaza las predicciones de la estrategia en predicciones/<mes>.parquet, sin tocar
    las de las otras (mismo formato que predecir.py)."""
    p = p.assign(estrategia=e)[[COL_CLIENTE, 'estrategia', COL_PROB]]
    if bd.existe_mes('predicciones', mes):
        previas = bd.leer_mes('predicciones', mes)
        p = pd.concat([previas[previas['estrategia'] != e], p], ignore_index=True)
    bd.escribir_mes('predicciones', mes, p)


# ------------------------------------------------------------------ paso 5: huella

def huella(archivo):
    """Cambia si cambia el contenido del archivo. Ignora los saltos de línea de Windows,
    para que dé lo mismo en la VM."""
    return hashlib.sha256(Path(archivo).read_bytes().replace(b'\r\n', b'\n')).hexdigest()[:16]


def _calentada(previas, e, huella_modelo, huella_features):
    if previas is None:
        return False
    fila = previas[previas['estrategia'] == e]
    return (len(fila) > 0 and fila['huella_modelo'].iloc[-1] == huella_modelo
            and fila['huella_features'].iloc[-1] == huella_features)


# ------------------------------------------------------------------ paso 7: reporte

# Valores de los experimentos para el test de oct-19 (paso 4). Ojo: ahí el N es el pico de
# la curva (argmax, 16 hilos), no el corte por vecinos del pipeline (8 hilos). Lo comparable
# con ellos es el pico del pipeline (n_max, ganancia_max); el corte por vecinos da un N menor
# y una ganancia apenas más baja, y en esa zona la curva es muy plana: un cambio chico en los
# árboles mueve mucho el N y casi nada la ganancia
EXPERIMENTOS = {'A': {'ganancia (M)': 292.3, 'AUC': 0.9232, 'N': 4091},
                'B': {'ganancia (M)': 290.1, 'AUC': 0.9240, 'N': 4011}}

_NUMERICAS = ['auc', 'n', 'ganancia_n', 'n_max', 'ganancia_max', 'n_usado', 'ganancia_usada']


def reporte_init(bd, cfg):
    """Imprime el calentamiento en la terminal y arma reportes/reporte_init.html. No escribe
    nada en el estado."""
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
    inicial, mes_test = campeon_inicial(metricas, list(cfg['modelos']))
    campeon = (f'Campeón inicial en fase 2: {inicial} (mayor ganancia N ese mes en el test de '
               f'{mes_test}).' if inicial else 'Sin campeón inicial: no hay tests del calentamiento.')
    print(f'\n{campeon}')
    print('\nTest de oct-19 contra los experimentos:\n')
    print(oct19.to_string(index=False))
    print('\nTests del calentamiento:\n')
    print(_resumen(metricas).to_string(index=False))
    if decisiones is not None and not decisiones.empty:
        print('\nEnvíos de nov-19 y dic-19:\n')
        print(decisiones[['mes', 'estrategia', 'n_envios', 'origen']].to_string(index=False))

    # Para el HTML (reportar._tabla redondea todo a 2): la AUC con 3 decimales, y las
    # ganancias (M) y diferencias (%) con 1
    oct19_html, tests_html = _formato_html(oct19), _formato_html(_resumen(metricas))
    nota = (f'<p><b>{campeon}</b></p><p>Ganancias en millones. <b>pico</b>: el punto más alto de la curva de ganancia, '
            'sin suavizar; es lo comparable con la "ganancia máxima" de los experimentos. '
            '<b>N ese mes</b>: el corte por vecinos del pipeline (promedio de '
            f'±{cfg["corte"]["ventana_vecinos"]} envíos) sobre la curva del test; es el que usa '
            'el campeón y el que se envía dos meses después.</p>')
    bloques = [('Test de oct-19 contra los experimentos', nota + reportar._tabla(oct19_html)),
               ('Tests del calentamiento', reportar._tabla(tests_html)),
               ('Evolución de los modelos', reportar._bloque_graficos(metricas)),
               ('Decisiones: envíos de nov-19 y dic-19', reportar._bloque_decisiones(decisiones)),
               ('Huellas del calentamiento', _bloque_huellas(calentamientos))]
    cuerpo = '\n'.join(f'<h2>{titulo}</h2>\n{contenido}' for titulo, contenido in bloques)
    html = (reportar._PLANTILLA.format(mes='201912', cuerpo=cuerpo)
            .replace('Reporte del pipeline · hasta 201912', 'Reporte del calentamiento · 2019')
            .replace('<title>Reporte del pipeline</title>', '<title>Reporte del calentamiento</title>')
            .replace('<p>Los tiempos de cada mes no incluyen esta etapa ni el commit.</p>',
                     '<p>Lo que dejó inicializar.py. Los minutos de cada entrenamiento no se '
                     'guardan en el estado: están solo en el log de la corrida.</p>'))
    salida = ruta(cfg, 'reportes') / 'reporte_init.html'
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(html, encoding='utf-8')
    print(f'\nReporte: {salida}')


def _de_inicializar(tabla):
    """Solo las filas que escribió inicializar.py (mes_corrida 0)."""
    if tabla is None:
        return None
    return tabla[tabla['mes_corrida'] == 0].copy()


def _resumen(metricas):
    m = metricas.sort_values(['mes', 'estrategia'])
    return pd.DataFrame({'mes': m['mes'], 'estrategia': m['estrategia'],
                         'ganancia N ese mes (Mes)': (m['ganancia_n'] / 1e6).round(1),
                         'N ese mes (Mes)': m['n'].astype(int),
                         'ganancia pico': (m['ganancia_max'] / 1e6).round(1),
                         'N pico': m['n_max'].astype(int),
                         'AUC': m['auc'].round(4)})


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
                'ganancia pico': pico, 'exp. ganancia pico': exp.get('ganancia (M)')}
        if exp:
            fila['dif. ganancia pico (%)'] = round(100 * (pico / exp['ganancia (M)'] - 1), 1)
        fila['N ese mes (Mes)'] = int(r.n)
        fila['ganancia N ese mes (Mes)'] = round(r.ganancia_n / 1e6, 1)
        filas.append(fila)
    return pd.DataFrame(filas)


def _formato_html(tabla):
    """Copia de la tabla con los números como texto: AUC con 3 decimales, ganancias
    (millones) y diferencias (%) con 1."""
    tabla = tabla.copy()
    for c in tabla.columns:
        decimales = 3 if 'AUC' in c else 1 if ('ganancia' in c or '(%)' in c) else None
        if decimales is not None:
            tabla[c] = tabla[c].map(lambda x, d=decimales: '' if pd.isna(x) else f'{x:.{d}f}')
    return tabla


def _bloque_huellas(calentamientos):
    if calentamientos is None or calentamientos.empty:
        return '<p>No hay tabla de calentamientos.</p>'
    return reportar._tabla(calentamientos[['estrategia', 'huella_modelo', 'huella_features']])


if __name__ == '__main__':
    main()
