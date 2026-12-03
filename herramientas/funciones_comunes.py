"""Funciones que usan varios archivos del repo (etapas, modelos y herramientas).

Si una función la necesita más de un archivo, va acá y se importa; no se copia. Así hay
una sola versión, y si tiene un error se arregla en un solo lugar.

    from herramientas.funciones_comunes import sumar_meses
"""
import os
import re
import urllib.request
from pathlib import Path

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
    """Ruta del dataset completo (rutas.dataset_completo). Si no está, lo descarga de
    cfg['url_dataset'] (~700 MB). Si ya está, no lo vuelve a bajar."""
    destino = ruta(cfg, 'dataset_completo')
    if destino.exists():
        return destino
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_name(destino.name + '.tmp')
    print(f'Descargando el dataset en {destino} (~700 MB)...')
    urllib.request.urlretrieve(cfg['url_dataset'], temporal)
    os.replace(temporal, destino)   # recién completo pasa a tener el nombre definitivo
    return destino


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
