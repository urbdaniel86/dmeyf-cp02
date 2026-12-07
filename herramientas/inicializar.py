"""Construye el estado inicial a partir de 2019. Se corre una vez, o cuando cambian
las features o los modelos. Frena si ya hay meses de 2020 procesados (primero, resetear):
escribe directo en la base (corrida=None).

0. Baja el dataset si no está y lo pasa a parquet, una sola vez (asegurar_dataset).
1. Carga 201901-201912 en la base (crudo), con el mismo formato que validar.py les da a los
   meses de 2020; si no, las features de los dos años no coinciden. Guarda la referencia
   de 2019 y, contra ella, neutraliza (NA) las variables rotas de cada mes, con el mismo
   detector que el pipeline usa con 2020 (validar._chequear_variables). Cuáles fueron se
   imprime (queda en el log de la corrida); no va a la tabla validacion.
2. Clase de 201901-201910 (la de nov y dic llega con 202001 y 202002).
3. Features de 201901-201912.
4. Calentamiento de cada estrategia activa, siempre con 2 meses entre train y el mes que
   predice:
   - test de sep-19 y predicción de nov-19 con su N;
   - test de oct-19 y predicción de dic-19 con su N. Estos
     modelos quedan vigentes para 2020.
   Deja metricas, predicciones y decisiones igual que las etapas (ver CLAUDE.md). No hay
   campeón: el primer mes, evaluar.py arranca con campeon_inicial.
5. Cada estrategia se guarda con una huella de su .py y de features.py: al volver a correr,
   la que no cambió se saltea, la nueva o modificada se rehace, y si cambian las features
   se rehacen todas.
6. Marca 2019 como procesado y guarda el snapshot en estado_inicial/.
7. Imprime los tests y arma reportes/reporte_pipeline.html, el mismo reporte que después
   completa cada mes del pipeline. --solo-reporte lo rehace con lo que haya en el estado
   (después de resetear, a mitad de 2020, o si falló este paso).

    python herramientas/inicializar.py
    python herramientas/inicializar.py --solo-reporte    # solo el reporte, no toca el estado
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herramientas.funciones_comunes import (COL_CLASE, COL_CLIENTE, COL_MES, COL_PROB, RAIZ,
                                            armar_entrenamiento, asegurar_dataset, calcular_clase,
                                            campeon_inicial,
                                            cargar_config, cargar_modelo, medir_predicciones,
                                            ruta, sumar_meses)
from pipeline import features, reportar
from pipeline.base_datos import BaseDatos
from pipeline.validar import _chequear_variables, construir_referencia


def main():
    # En Windows, con la salida redirigida (| tee), Python no escribe en UTF-8 y los acentos
    # y los "·" salen rotos
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--solo-reporte', action='store_true',
                        help='solo arma reportes/reporte_pipeline.html con lo que hay en el estado, sin tocarlo')
    args = parser.parse_args()

    cfg = cargar_config()
    bd = BaseDatos(cfg)
    if args.solo_reporte:
        reporte(bd, cfg)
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
        reporte(bd, cfg)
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
    """Pasos 0 a 2: dataset, referencia de 2019, crudo de cada mes (con sus variables rotas
    neutralizadas) y clase.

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
        partes.append(crudo)
        clientes[m] = crudo[COL_CLIENTE]
    con.close()

    # La referencia va antes de escribir el crudo: para saber si una variable está rota en
    # un mes hay que compararla con todo el año. Se arma con 2019 como viene, sin neutralizar
    # (las medianas de construir_referencia aguantan un mes roto)
    referencia = construir_referencia(pd.concat(partes, ignore_index=True),
                                      cfg['validacion']['psi_bins'])
    bd.guardar_referencia(referencia)

    for m, crudo in zip(meses, partes):
        # Las variables rotas del mes pasan a NA antes de escribir el crudo, con el detector
        # que validar.py usa con los meses de 2020: así los lags y deltas de 2019 tampoco
        # heredan ceros falsos. Del detector se usa solo lo que marca para neutralizar (el
        # drift, que en 2020 solo se registra, acá no se guarda)
        hallazgos = []
        _chequear_variables(crudo, referencia, cfg['validacion'], hallazgos)
        rotas = [h for h in hallazgos if h['neutralizar']]
        crudo[[h['variable'] for h in rotas]] = np.nan
        bd.escribir_mes('crudo', m, crudo)
        print(f'  crudo {m}: {len(crudo):,} clientes · {len(rotas)} variables neutralizadas')
        for h in rotas:
            print(f'    {h["variable"]}: {h["detalle"]}')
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

def reporte(bd, cfg):
    """Imprime en la terminal el campeón inicial y los tests del calentamiento, y arma
    reportes/reporte_pipeline.html con reportar.armar_reporte: el mismo reporte que el
    pipeline rehace cada mes, con todo lo que hay en el estado hasta el último mes
    procesado. No escribe nada en el estado."""
    metricas = bd.leer_tabla('metricas')
    if metricas is None or metricas.empty:
        sys.exit('No hay métricas del calentamiento: falta correr herramientas/inicializar.py')

    inicial, mes_test = campeon_inicial(metricas, list(cfg['modelos']))
    print(f'\nCampeón inicial: {inicial} (mayor ganancia N ese mes en el test de {mes_test}).'
          if inicial else '\nSin campeón inicial: no hay tests del calentamiento.')
    print('\nTests del calentamiento:\n')
    print(_resumen(metricas[metricas['mes_corrida'] == 0]).to_string(index=False))

    mes = bd.ultimo_mes_procesado()
    salida = ruta(cfg, 'reportes') / 'reporte_pipeline.html'
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(reportar.armar_reporte(bd, cfg, mes), encoding='utf-8')
    print(f'\nReporte (hasta {mes}): {salida}')


def _resumen(metricas):
    """Los tests del calentamiento, para la terminal: ganancias en millones."""
    m = metricas.sort_values(['mes', 'estrategia'])
    numero = lambda c: pd.to_numeric(m[c], errors='coerce')
    return pd.DataFrame({'mes': m['mes'], 'estrategia': m['estrategia'],
                         'ganancia N ese mes (Mes)': (numero('ganancia_n') / 1e6).round(1),
                         'N ese mes (Mes)': numero('n').astype(int),
                         'ganancia pico': (numero('ganancia_max') / 1e6).round(1),
                         'N pico': numero('n_max').astype(int),
                         'AUC': numero('auc').round(4)})


if __name__ == '__main__':
    main()
