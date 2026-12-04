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
   El calentamiento es el mismo en fase 1 y en fase 2: nunca hay campeón.
5. El calentamiento se guarda por estrategia, con una huella de su .py y de features.py en
   la tabla calentamientos (estrategia, huella_modelo, huella_features). Al volver a
   correr, la que no cambió se saltea, una nueva o modificada se rehace entera, y si
   cambian las features se rehacen todas. Las filas de una estrategia se reescriben con
   bd.reemplazar_en_tabla, sin duplicar ni tocar las de las otras.
6. Marca 201901-201912 como procesados y guarda todo como snapshot en estado_inicial/
   (bd.guardar_snapshot), incluidos los modelos entrenados.

    python herramientas/inicializar.py
"""
import hashlib
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herramientas.funciones_comunes import (COL_CLASE, COL_CLIENTE, COL_MES, COL_PROB, RAIZ,
                                            armar_entrenamiento, asegurar_dataset, calcular_clase,
                                            cargar_config, cargar_modelo, medir_predicciones,
                                            sumar_meses)
from pipeline import features
from pipeline.base_datos import BaseDatos
from pipeline.validar import construir_referencia


def main():
    # En Windows, con la salida redirigida (| tee), Python no escribe en UTF-8 y los acentos
    # y los "·" salen rotos
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    cfg = cargar_config()
    bd = BaseDatos(cfg)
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


if __name__ == '__main__':
    main()
