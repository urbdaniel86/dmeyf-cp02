"""Funciones que usan varios archivos del repo (etapas, modelos y herramientas).

Si una función la necesita más de un archivo, va acá y se importa; no se copia. Así hay
una sola versión, y si tiene un error se arregla en un solo lugar.

    from herramientas.funciones_comunes import sumar_meses
"""
import importlib
import os
import re
import urllib.request
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

# Raíz del repo: las rutas de config.yaml son relativas a ella
RAIZ = Path(__file__).resolve().parents[1]

COL_CLIENTE = 'numero_de_cliente'
COL_MES = 'foto_mes'
COL_CLASE = 'clase_ternaria'


class FrenoDePipeline(Exception):
    """Un STOP: la corrida frena sin tocar el estado. La lanza una etapa y la atrapa
    correr_pipeline.py, que muestra el motivo."""


def cargar_config(ruta=RAIZ / 'config.yaml'):
    """Lee config.yaml."""
    return yaml.safe_load(Path(ruta).read_text(encoding='utf-8'))


def ruta(cfg, clave):
    """Ruta absoluta de cfg['rutas'][clave]. Si en el config es relativa, cuelga de la raíz."""
    return RAIZ / cfg['rutas'][clave]


def sumar_meses(yyyymm, k):
    """Corre un mes yyyymm k lugares (k negativo va hacia atrás).

    Los meses yyyymm no se pueden sumar directo (201912 + 1 = 201913 no existe): se pasan
    a cantidad de meses, se suma k y se vuelven a yyyymm.
    sumar_meses(201912, 1) -> 202001 · sumar_meses(202001, -2) -> 201911
    """
    total = (yyyymm // 100) * 12 + yyyymm % 100 - 1 + k
    return (total // 12) * 100 + total % 12 + 1


def asegurar_dataset(cfg):
    """Ruta del dataset completo en parquet (rutas.dataset_parquet), para leer con duckdb
    (read_parquet).

    Si no está, lo arma una sola vez: descarga el csv.gz de cfg['url_dataset'] a
    rutas.dataset_completo (~700 MB, si no estaba) y lo convierte a parquet. Leer el
    parquet tarda segundos; el csv.gz, minutos (gzip se descomprime con un solo núcleo).
    Los tipos son los mismos que leyendo el csv.gz con sample_size=-1.
    """
    parquet = ruta(cfg, 'dataset_parquet')
    if parquet.exists():
        return parquet
    csv = ruta(cfg, 'dataset_completo')
    if not csv.exists():
        csv.parent.mkdir(parents=True, exist_ok=True)
        temporal = csv.with_name(csv.name + '.tmp')
        print(f'Descargando el dataset en {csv} (~700 MB)...')
        urllib.request.urlretrieve(cfg['url_dataset'], temporal)
        os.replace(temporal, csv)   # recién completo pasa a tener el nombre definitivo
    print(f'Convirtiendo {csv.name} a parquet (una sola vez)...')
    temporal = parquet.with_name(parquet.name + '.tmp')
    con = duckdb.connect()
    # sample_size=-1: infiere los tipos mirando todo el archivo, no solo el principio
    con.execute(f"""COPY (SELECT * FROM read_csv('{csv.as_posix()}', sample_size=-1))
                    TO '{temporal.as_posix()}' (FORMAT parquet)""")
    con.close()
    os.replace(temporal, parquet)   # si se corta a mitad, no queda un parquet incompleto
    return parquet


def mes_de_archivo(archivo):
    """El mes yyyymm del nombre de un archivo de input (202001.csv -> 202001), o None si
    el nombre no tiene ese formato o el mes no existe (202013.csv)."""
    m = re.fullmatch(r'(\d{4})(\d{2})', Path(archivo).stem)
    if not m or not 1 <= int(m.group(2)) <= 12:
        return None
    return int(m.group(0))


def calcular_clase(clientes_m2, clientes_m1, clientes_m):
    """Clase definitiva de los clientes de M-2, con la lógica de la cátedra (z101).

    Recibe los numero_de_cliente presentes en M-2, M-1 y M:
    - BAJA+2: estaba en M-1 y no está en M
    - BAJA+1: no estaba en M-1 ni está en M
    - CONTINUA: está en M (incluye al que faltó en M-1 y volvió)
    Devuelve un DataFrame con numero_de_cliente y clase_ternaria, ordenado por cliente.
    """
    clientes = pd.Series(sorted(set(clientes_m2)), name=COL_CLIENTE)
    en_m1 = clientes.isin(set(clientes_m1))
    en_m = clientes.isin(set(clientes_m))
    clase = pd.Series('CONTINUA', index=clientes.index)
    clase[~en_m & en_m1] = 'BAJA+2'
    clase[~en_m & ~en_m1] = 'BAJA+1'
    return pd.DataFrame({COL_CLIENTE: clientes, COL_CLASE: clase})


def cargar_modelo(estrategia):
    """El módulo de una estrategia de config.yaml: 'A' -> modelos/modelo_a.py."""
    return importlib.import_module(f'modelos.modelo_{estrategia.lower()}')


def armar_entrenamiento(bd, meses, corrida=None):
    """Features de los meses pedidos con su clase, apilados, para entrenar un modelo.

    Todos los clientes de esos meses tienen que tener clase: si falta alguna, el mes
    todavía no es entrenable y es un error. Las features pasan a float32 (es lo que usa
    LightGBM) para que 6 meses entren en memoria.
    """
    clases = bd.leer_tabla('clases', corrida=corrida)
    partes = []
    for mes in meses:
        df = bd.leer_mes('features', mes, corrida=corrida)
        variables = [c for c in df.columns if c not in (COL_CLIENTE, COL_MES)]
        df[variables] = df[variables].astype('float32')
        clase = clases.loc[clases[COL_MES] == mes, [COL_CLIENTE, COL_CLASE]]
        df = df.merge(clase, on=COL_CLIENTE, how='left')
        faltan = int(df[COL_CLASE].isna().sum())
        if faltan:
            raise ValueError(f'{faltan} clientes de {mes} no tienen clase: no se puede entrenar con ese mes')
        partes.append(df)
    return pd.concat(partes, ignore_index=True)


def agregar_avisos(bd, mes, etapa, detalles):
    """Suma avisos de una etapa a la tabla avisos de la corrida, sin pisar los de las otras
    etapas. Si la etapa se repite, reemplaza sus avisos anteriores."""
    previo = bd.leer_tabla('avisos', corrida=mes)
    filas = []
    if previo is not None:
        filas = previo[(previo['mes_corrida'] == mes) & (previo['etapa'] != etapa)]
        filas = filas[['etapa', 'detalle']].to_dict('records')
    filas += [{'etapa': etapa, 'detalle': d} for d in detalles]
    bd.escribir_tabla('avisos', pd.DataFrame(filas, columns=['etapa', 'detalle']), corrida=mes)


# ------------------------------------------------------------------ curvas de ganancia
# Las usan evaluar.py (cada mes, con la clase de M-2) e inicializar.py (tests de sep y oct)

COL_PROB = 'probabilidad'


def curva_ganancia(df, cfg):
    """Ganancia acumulada al estimular a los top 1, 2, ..., n clientes de un mes con clase.

    df trae numero_de_cliente, probabilidad y clase_ternaria. Se ordena por probabilidad
    descendente, y por cliente ante empates para que sea reproducible. Cada BAJA+2 suma
    ganancia.acierto y cualquier otro cliente suma ganancia.error.
    Devuelve un array: la posición i es la ganancia de mandar a los top i+1.
    """
    orden = df.sort_values([COL_PROB, COL_CLIENTE], ascending=[False, True], kind='stable')
    acierto = (orden[COL_CLASE] == 'BAJA+2').to_numpy()
    g = cfg['ganancia']
    return np.cumsum(np.where(acierto, g['acierto'], g['error']))


def corte_por_vecinos(curva, ventana):
    """El corte N de una curva: donde es máximo el promedio de la curva en ±ventana envíos.

    Así se elige una meseta y no un pico suelto. Cerca de los bordes la ventana se achica
    a los puntos que hay. Ante empates, el N más chico.
    Devuelve (N, ganancia en N): la ganancia es la de la curva original, sin promediar,
    y es la que se compara para elegir el campeón.
    """
    n = len(curva)
    acumulada = np.concatenate([[0.0], np.cumsum(curva, dtype=float)])
    i = np.arange(n)
    desde = np.maximum(i - ventana, 0)
    hasta = np.minimum(i + ventana, n - 1)
    promedio = (acumulada[hasta + 1] - acumulada[desde]) / (hasta - desde + 1)
    mejor = int(np.argmax(promedio))
    return mejor + 1, curva[mejor]


def auc(df, positivas=('BAJA+2',)):
    """AUC de la probabilidad contra las clases positivas, calculada con rangos (sin
    dependencias nuevas). Los empates de probabilidad cuentan la mitad. Si no hay
    positivos o no hay negativos, devuelve NaN."""
    es_pos = df[COL_CLASE].isin(positivas).to_numpy()
    n_pos, n_neg = es_pos.sum(), (~es_pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    rangos = df[COL_PROB].rank(method='average').to_numpy()
    return float((rangos[es_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def medir_predicciones(df, cfg, n_usado=None):
    """Las métricas de las predicciones de una estrategia para un mes con clase.

    df: numero_de_cliente, probabilidad, clase_ternaria. n_usado: el corte con que se
    mandó ese mes, si se conoce. Devuelve un dict: auc, n (corte por vecinos),
    ganancia_n (ganancia en ese N: la que compara el campeón), n_max y ganancia_max (el
    pico de la curva), y n_usado / ganancia_usada (lo que de verdad se hubiera ganado).
    """
    curva = curva_ganancia(df, cfg)
    n, ganancia_n = corte_por_vecinos(curva, cfg['corte']['ventana_vecinos'])
    pico = int(np.argmax(curva))
    usado = int(min(n_usado, len(curva))) if n_usado else None
    return {'auc': auc(df), 'n': n, 'ganancia_n': float(ganancia_n),
            'n_max': pico + 1, 'ganancia_max': float(curva[pico]),
            'n_usado': usado, 'ganancia_usada': float(curva[usado - 1]) if usado else np.nan}


def campeon_inicial(metricas, estrategias):
    """El campeón con que arranca la fase 2: la estrategia activa con mayor ganancia_n en el
    último test del calentamiento (las métricas que dejó inicializar.py, mes_corrida 0; hoy,
    oct-19). Devuelve (estrategia, mes del test), o (None, None) si no hay calentamiento.

    La usan evaluar.py (el primer mes de fase 2) y el reporte de inicializar.py.
    """
    if metricas is None or metricas.empty:
        return None, None
    m = metricas[(metricas['mes_corrida'] == 0) & metricas['estrategia'].isin(estrategias)]
    if m.empty:
        return None, None
    ultimo = m[m['mes'] == m['mes'].max()].drop_duplicates('estrategia', keep='last')
    fila = ultimo.loc[pd.to_numeric(ultimo['ganancia_n']).idxmax()]
    return fila['estrategia'], int(fila['mes'])
