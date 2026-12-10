"""Etapa 1. VALIDAR el archivo del mes M antes de tocar nada.

Chequea:
- El mes: que no esté procesado y que sea el siguiente al último procesado, y que las
  filas sean de ese mes (si la mayoría trae otro foto_mes, es STOP).
- Columnas y tipos contra los esperados (los de 2019).
- Cantidad de clientes contra el mes anterior.
- Variables rotas: todo NA, o constante (por ejemplo, todo cero) cuando en 2019 no lo era.
- Drift contra 2019 (PSI).

Cada hallazgo tiene un nivel:
- STOP: frena la corrida sin tocar el estado (lanza FrenoDePipeline).
- ALERTA: se registra y la corrida sigue. Si la variable está rota o falta, se marca para
  neutralizar (NA) en la etapa 2.
- INFO: solo se registra.
Los hallazgos quedan en la tabla validacion. El mes leído y normalizado (columnas de
2019, en su orden, numéricas, ordenado por cliente) queda en staging como "recibido" para
la etapa 2.

Lo "normal" sale de la referencia de 2019, que arma construir_referencia() y guarda
herramientas/inicializar.py. Los umbrales están en config.yaml (validacion).
"""
import textwrap

import numpy as np
import pandas as pd

from herramientas.funciones_comunes import (COL_CLASE, COL_CLIENTE, COL_MES, FrenoDePipeline,
                                            mes_de_archivo, sumar_meses)

ETAPA = 'validar'


# ---------------------------------------------------------------------- referencia de 2019

def construir_referencia(df, bins=10):
    """Lo "normal" de cada variable según los meses de df (2019, sin clase).

    Por variable: mediana entre meses de la fracción de nulos, de ceros y de valores
    distintos (mediana y no máximo: así un mes roto de 2019 no vuelve "normal" una
    rotura), y los bins (cuantiles de todos los meses juntos) con su proporción, para el PSI.
    """
    variables = [c for c in df.columns if c not in (COL_CLIENTE, COL_MES, COL_CLASE)]
    por_mes = df.groupby(COL_MES)
    referencia = {'meses': sorted(int(m) for m in df[COL_MES].unique()),
                  'columnas': variables, 'variables': {}}
    for v in variables:
        valores = df[v].to_numpy(dtype=np.float64)
        no_nulos = valores[~np.isnan(valores)]
        cortes = (np.unique(np.quantile(no_nulos, np.linspace(0, 1, bins + 1)[1:-1]))
                  if len(no_nulos) else np.array([]))
        referencia['variables'][v] = {
            'nulos_mediana': float(por_mes[v].apply(lambda s: s.isna().mean()).median()),
            'ceros_mediana': float(por_mes[v].apply(lambda s: (s == 0).mean()).median()),
            'distintos_mediana': float(por_mes[v].nunique().median()),
            'cortes': cortes.tolist(),
            'proporciones': _proporciones(valores, cortes).tolist(),
        }
    return referencia


def _proporciones(valores, cortes):
    """Fracción de valores en cada bin definido por los cortes, más una última para los NA."""
    nulos = np.isnan(valores)
    bin_de = np.searchsorted(cortes, valores[~nulos], side='right')
    cuenta = np.bincount(bin_de, minlength=len(cortes) + 1).astype(float)
    return np.append(cuenta, nulos.sum()) / max(len(valores), 1)


def psi(esperado, actual, epsilon=1e-4):
    """Population Stability Index entre dos distribuciones por bin."""
    e = np.clip(np.asarray(esperado), epsilon, None)
    a = np.clip(np.asarray(actual), epsilon, None)
    return float(np.sum((a - e) * np.log(a / e)))


# ---------------------------------------------------------------------- etapa

def ejecutar(archivo, bd, cfg):
    """Valida input/<yyyymm>.csv. Devuelve el mes. Lanza FrenoDePipeline si hay un STOP."""
    mes = _validar_mes(archivo, bd)
    try:
        df = pd.read_csv(archivo, low_memory=False)
    except Exception as e:
        raise FrenoDePipeline(f'No se pudo leer {archivo}: {e}')
    if df.empty:
        raise FrenoDePipeline(f'{archivo} no tiene filas')
    if COL_CLIENTE not in df.columns:
        raise FrenoDePipeline(f'{archivo} no tiene la columna {COL_CLIENTE}')

    referencia = bd.leer_referencia()
    umbrales = cfg['validacion']
    hallazgos = []
    df = _normalizar(df, mes, referencia, umbrales, hallazgos)
    _chequear_clientes(df, mes, bd, umbrales, hallazgos)
    _chequear_variables(df, referencia, umbrales, hallazgos)

    tabla = pd.DataFrame(hallazgos, columns=['nivel', 'chequeo', 'variable', 'valor',
                                             'detalle', 'neutralizar'])
    bd.escribir_mes('recibido', mes, df, corrida=mes)
    bd.escribir_tabla('validacion', tabla, corrida=mes)
    bd.marcar_etapa(mes, ETAPA)

    alertas = tabla[tabla['nivel'] == 'ALERTA']
    print(f'    {len(df):,} clientes · {len(alertas)} alertas '
          f'({int(tabla["neutralizar"].sum())} variables a neutralizar) · '
          f'{(tabla["nivel"] == "INFO").sum()} info', flush=True)
    # Las variables rotas y el drift pueden ser decenas: van agrupados, con sus nombres (el
    # detalle de cada una queda en la tabla validacion). Las otras alertas (columna
    # faltante, tipo, clientes) son raras y van una por línea
    rotas = alertas[alertas['chequeo'] == 'rota']
    drift = alertas[alertas['chequeo'] == 'drift']
    for _, h in alertas[~alertas['chequeo'].isin(['rota', 'drift'])].iterrows():
        print(f'    ALERTA {h["chequeo"]} {h["variable"] or ""}: {h["detalle"]}', flush=True)
    # Un título por motivo (por ejemplo "Constante (0)…") y abajo sus variables
    for detalle, grupo in rotas.groupby('detalle', sort=False):
        _imprimir_lista(f'ALERTA rota · {detalle} ({len(grupo)}, se neutralizan):', grupo['variable'])
    if len(drift):
        # De mayor a menor PSI: si la lista se recorta, quedan las que más se movieron
        drift = drift.sort_values('valor', ascending=False)
        _imprimir_lista(f'ALERTA drift · PSI contra 2019 ({len(drift)}, solo se registra):',
                        [f'{h["variable"]} {h["valor"]:.2f}' for _, h in drift.iterrows()])
    return mes


# Cuántos elementos de cada lista se muestran en la consola; el resto está en el reporte
# (pestaña Calidad de datos) y en la tabla validacion
_MAXIMO_EN_CONSOLA = 10


def _imprimir_lista(titulo, elementos):
    """El título en un renglón y abajo la lista, en renglones de hasta 100 caracteres.
    Si es larga, muestra los primeros _MAXIMO_EN_CONSOLA y cuántos quedan."""
    elementos = list(elementos)
    texto = ' · '.join(elementos[:_MAXIMO_EN_CONSOLA])
    if len(elementos) > _MAXIMO_EN_CONSOLA:
        texto += f' (+{len(elementos) - _MAXIMO_EN_CONSOLA} más, en el reporte)'
    print(f'    {titulo}', flush=True)
    print(textwrap.fill(texto, width=100, initial_indent='      ', subsequent_indent='      '),
          flush=True)


def _validar_mes(archivo, bd):
    """STOP si el nombre no es un mes, si el mes ya se procesó o si no es el siguiente."""
    mes = mes_de_archivo(archivo)
    if mes is None:
        raise FrenoDePipeline(f'El nombre de {archivo} no es <yyyymm>.csv')
    procesados = bd.meses_procesados()
    if not procesados:
        raise FrenoDePipeline('No hay meses procesados: falta correr herramientas/inicializar.py')
    if mes in procesados:
        raise FrenoDePipeline(f'{mes} ya fue procesado: cada archivo se procesa una sola vez')
    esperado = sumar_meses(procesados[-1], 1)
    if mes != esperado:
        raise FrenoDePipeline(f'Llegó {mes}, pero el siguiente a procesar es {esperado}')
    return mes


def _normalizar(df, mes, referencia, umbrales, hallazgos):
    """Deja el mes con las columnas de 2019, en su orden, numéricas y ordenado por cliente."""
    columnas = referencia['columnas']

    # Clientes: sin vacíos ni repetidos
    df[COL_CLIENTE] = pd.to_numeric(df[COL_CLIENTE], errors='coerce')
    sin_cliente = int(df[COL_CLIENTE].isna().sum())
    if sin_cliente:
        _agregar(hallazgos, 'ALERTA', 'clientes', None, sin_cliente,
                 f'{sin_cliente} filas sin numero_de_cliente válido: se descartan')
        df = df[df[COL_CLIENTE].notna()]
    repetidos = int(df[COL_CLIENTE].duplicated().sum())
    if repetidos:
        _agregar(hallazgos, 'ALERTA', 'clientes', None, repetidos,
                 f'{repetidos} clientes repetidos: se queda la primera fila de cada uno')
        df = df.drop_duplicates(COL_CLIENTE, keep='first')

    # foto_mes: manda el nombre del archivo. Pero si la mayoría de las filas es de otro mes,
    # el archivo es de otro mes: procesarlo grabaría una clase de M-2 equivocada para siempre
    foto_mes = pd.to_numeric(df[COL_MES], errors='coerce') if COL_MES in df.columns else None
    if foto_mes is not None and not (foto_mes == mes).all():
        distintos = float((foto_mes != mes).mean())
        if distintos > umbrales['foto_mes_distinto_max']:
            otros = ', '.join(str(m) for m in foto_mes[foto_mes != mes].value_counts().index[:3])
            raise FrenoDePipeline(f'El {distintos:.0%} de las filas de {mes}.csv tiene otro foto_mes '
                                  f'({otros}): parece un archivo de otro mes')
        _agregar(hallazgos, 'ALERTA', 'foto_mes', COL_MES, round(distintos, 4),
                 f'{distintos:.1%} de las filas con foto_mes distinto al del archivo: se usa {mes}')

    # Columnas de más y de menos
    if COL_CLASE in df.columns:
        _agregar(hallazgos, 'INFO', 'columna_sobrante', COL_CLASE, None,
                 'El archivo trae la clase: se descarta')
    for c in df.columns:
        if c not in columnas and c not in (COL_CLIENTE, COL_MES, COL_CLASE):
            _agregar(hallazgos, 'INFO', 'columna_sobrante', c, None,
                     'No está en 2019: se descarta')
    for c in columnas:
        if c not in df.columns:
            _agregar(hallazgos, 'ALERTA', 'columna_faltante', c, None,
                     'No viene en el archivo: entra como NA', neutralizar=True)

    # Tipos: todas las variables son numéricas
    salida = {COL_CLIENTE: df[COL_CLIENTE].astype('int64'), COL_MES: mes}
    for c in columnas:
        if c not in df.columns:
            salida[c] = np.nan
            continue
        columna = df[c]
        if not pd.api.types.is_numeric_dtype(columna):
            numerica = pd.to_numeric(columna, errors='coerce')
            perdidos = int((numerica.isna() & columna.notna()).sum())
            _agregar(hallazgos, 'ALERTA', 'tipo', c, perdidos,
                     f'No es numérica: {perdidos} valores no convertibles pasan a NA')
            columna = numerica
        salida[c] = columna.astype('float64')
    return (pd.DataFrame(salida, index=df.index)
            .sort_values(COL_CLIENTE, kind='stable').reset_index(drop=True))


def _chequear_clientes(df, mes, bd, umbrales, hallazgos):
    clientes = len(df)
    _agregar(hallazgos, 'INFO', 'clientes', None, clientes, f'{clientes:,} clientes')
    anterior = sumar_meses(mes, -1)
    if not bd.existe_mes('crudo', anterior):
        return
    previos = len(bd.leer_mes('crudo', anterior, columnas=[COL_CLIENTE]))
    caida = 1 - clientes / previos
    if caida > umbrales['caida_clientes_max']:
        _agregar(hallazgos, 'ALERTA', 'caida_clientes', None, round(caida, 4),
                 f'{clientes:,} clientes contra {previos:,} en {anterior} ({caida:.1%} menos)')


def _chequear_variables(df, referencia, umbrales, hallazgos):
    faltantes = {h['variable'] for h in hallazgos if h['chequeo'] == 'columna_faltante'}
    for v, ref in referencia['variables'].items():
        if v in faltantes:
            continue
        valores = df[v].to_numpy(dtype=np.float64)
        nulos = np.isnan(valores)
        if (nulos.mean() >= umbrales['rota_nulos_min']
                and ref['nulos_mediana'] < umbrales['vacia_en_2019']):
            _agregar(hallazgos, 'ALERTA', 'rota', v, round(float(nulos.mean()), 4),
                     f'{nulos.mean():.2%} NA, y en 2019 la mediana era {ref["nulos_mediana"]:.2%}',
                     neutralizar=True)
            continue
        distintos = len(np.unique(valores[~nulos]))
        if (distintos == 1 and ref['distintos_mediana'] > 1
                and ref['ceros_mediana'] < umbrales['vacia_en_2019']):
            unico = valores[~nulos][0]
            _agregar(hallazgos, 'ALERTA', 'rota', v, float(unico),
                     f'Constante ({unico:g}) en todos los clientes, y en 2019 no lo era',
                     neutralizar=True)
            continue
        indice = psi(ref['proporciones'], _proporciones(valores, np.array(ref['cortes'])))
        if indice >= umbrales['psi_alerta']:
            _agregar(hallazgos, 'ALERTA', 'drift', v, round(indice, 4), f'PSI {indice:.2f} contra 2019')
        elif indice >= umbrales['psi_info']:
            _agregar(hallazgos, 'INFO', 'drift', v, round(indice, 4), f'PSI {indice:.2f} contra 2019')


def _agregar(hallazgos, nivel, chequeo, variable, valor, detalle, neutralizar=False):
    hallazgos.append({'nivel': nivel, 'chequeo': chequeo, 'variable': variable,
                      'valor': None if valor is None else float(valor),
                      'detalle': detalle, 'neutralizar': neutralizar})
