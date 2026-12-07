"""Prueba del reporte (pipeline/reportar.py, el dashboard interactivo) con datos inventados.

Arma una base falsa en memoria, con las mismas tablas y columnas que deja el pipeline, y
genera el HTML con reportar.armar_reporte, igual que la etapa 5. No lee ni escribe el estado
y no necesita haber corrido inicializar.py: sirve para ver el reporte sin tener un estado.

Escenario: estrategias A y B; calentamiento de 2019 (tests de sep y oct-19, predicciones de
nov y dic-19) y corridas de 202001 a 202004. En 202002 y 202004 llega una variable rota (con
su aviso) y en 202004 además drift alto y una columna faltante, para que se vea la solapa de
calidad de datos y que el filtro de mes cambia lo que muestra. Los números son inventados:
sirve para ver el diseño y que no falle, no para sacar conclusiones.

    python exploracion/probar_dashboard.py            # deja datos/dashboard_prueba.html
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herramientas.funciones_comunes import (COL_CLASE, COL_CLIENTE, COL_MES, COL_PROB, RAIZ,   # noqa: E402
                                            cargar_config, medir_predicciones, sumar_meses)
from pipeline import reportar   # noqa: E402

SEMILLA = 17
CLIENTES = 80_000              # por mes (el real ronda los 160.000; con menos alcanza y es más rápido)
TASA_BAJA2 = 0.006
TASA_BAJA1 = 0.005
ESTRATEGIAS = {'A': 1.6, 'B': 1.9}   # qué tanto separa cada estrategia a los BAJA+2 (más es mejor)
CORRIDAS = [202001, 202002, 202003, 202004]
ROTAS = {202002: 'cprestamos_prendarios', 202004: 'mpayroll'}   # corrida -> variable que llega rota
SALIDA = RAIZ / 'datos' / 'dashboard_prueba.html'


class BaseFalsa:
    """Lo mínimo de BaseDatos que usan reportar.py y el dashboard, en memoria.
    Ignora corrida: acá no hay staging."""

    def __init__(self):
        self.tablas = {}
        self.meses = {}   # (categoria, mes) -> DataFrame

    def leer_tabla(self, nombre, corrida=None):
        return self.tablas.get(nombre)

    def escribir_tabla(self, nombre, df, corrida=None):
        df = df.assign(mes_corrida=corrida or 0)
        previo = self.tablas.get(nombre)
        if previo is not None and corrida:
            previo = previo[previo['mes_corrida'] != corrida]
        self.tablas[nombre] = df if previo is None else pd.concat([previo, df], ignore_index=True)

    def existe_mes(self, categoria, mes, corrida=None):
        return (categoria, mes) in self.meses

    def leer_mes(self, categoria, mes, corrida=None, columnas=None):
        df = self.meses[(categoria, mes)]
        return df[columnas] if columnas else df


def _agregar(bd, nombre, filas, mes_corrida):
    bd.escribir_tabla(nombre, pd.DataFrame(filas), corrida=mes_corrida)


def _mes_con_clase(rng, mes):
    """Clientes de un mes con su clase y la probabilidad que le daría cada estrategia."""
    n = CLIENTES + int(rng.integers(-1500, 1500))
    u = rng.random(n)
    clase = np.where(u < TASA_BAJA2, 'BAJA+2', np.where(u < TASA_BAJA2 + TASA_BAJA1, 'BAJA+1', 'CONTINUA'))
    clientes = np.arange(1, n + 1)
    clases = pd.DataFrame({COL_MES: mes, COL_CLIENTE: clientes, COL_CLASE: clase})
    preds = []
    for e, fuerza in ESTRATEGIAS.items():
        senal = rng.normal(0, 1, n) + fuerza * (clase == 'BAJA+2') + 0.6 * (clase == 'BAJA+1')
        prob = 1 / (1 + np.exp(-(senal - 5.2 + rng.normal(0, 0.1))))
        preds.append(pd.DataFrame({COL_CLIENTE: clientes, 'estrategia': e, COL_PROB: prob}))
    return clases, pd.concat(preds, ignore_index=True)


def armar_base(cfg):
    rng = np.random.default_rng(SEMILLA)
    bd = BaseFalsa()
    # Meses con clase: los tests del calentamiento y todos los M-2 de las corridas
    con_clase = [201909, 201910, 201911, 201912] + [sumar_meses(m, -2) for m in CORRIDAS if sumar_meses(m, -2) > 201912]
    medidas = {}
    for mes in con_clase:
        clases, preds = _mes_con_clase(rng, mes)
        _agregar(bd, 'clases', clases, 0 if mes <= 201912 else sumar_meses(mes, 2))
        bd.meses[('predicciones', mes)] = preds
        bd.meses[('crudo', mes)] = clases[[COL_CLIENTE]]
        for e, p in preds.groupby('estrategia'):
            medidas[(mes, e)] = p.merge(clases[[COL_CLIENTE, COL_CLASE]], on=COL_CLIENTE)
    for mes in CORRIDAS:   # meses sin clase todavía: solo cantidad de clientes (para la caída)
        if ('crudo', mes) not in bd.meses:
            bd.meses[('crudo', mes)] = pd.DataFrame({COL_CLIENTE: np.arange(1, CLIENTES + 1)})

    # Calentamiento: tests de sep y oct-19; nov y dic-19 se mandan con el N del test de oct
    n_envios = {}
    for mes in (201909, 201910):
        filas = []
        for e in ESTRATEGIAS:
            filas.append({'mes': mes, 'estrategia': e, **medir_predicciones(medidas[(mes, e)], cfg)})
            n_envios[e] = filas[-1]['n']
        _agregar(bd, 'metricas', filas, 0)
    oct19 = bd.tablas['metricas'].query('mes == 201910')
    campeon = oct19.loc[oct19['ganancia_n'].idxmax(), 'estrategia']
    _agregar(bd, 'decisiones', [{'mes': m, 'estrategia': e, 'n_envios': n_envios[e], 'campeon': False,
                                 'origen': 'calentamiento'} for m in (201911, 201912) for e in ESTRATEGIAS], 0)

    # Corridas de 2020: cada mes M mide la curva de M-2, decide campeón y corte, predice M
    margen = cfg['campeon']['margen']
    for mes in CORRIDAS:
        m2 = sumar_meses(mes, -2)
        enviados = bd.tablas['decisiones'].query('mes == @m2').set_index('estrategia')['n_envios']
        filas = [{'mes': m2, 'estrategia': e, **medir_predicciones(medidas[(m2, e)], cfg, n_usado=enviados[e])}
                 for e in ESTRATEGIAS]
        _agregar(bd, 'metricas', filas, mes)
        g = {f['estrategia']: f['ganancia_n'] for f in filas}
        retadora = max((e for e in g if e != campeon), key=g.get)
        if g[retadora] > g[campeon] * (1 + margen):
            campeon = retadora
        _agregar(bd, 'decisiones', [{'mes': mes, 'estrategia': f['estrategia'], 'n_envios': f['n'],
                                     'campeon': f['estrategia'] == campeon, 'origen': 'R1 + margen'}
                                    for f in filas], mes)

        _agregar(bd, 'tiempos', [{'etapa': et, 'segundos': s * rng.uniform(.8, 1.2)} for et, s in
                                 (('validar', 25), ('actualizar', 140), ('evaluar', 260), ('predecir', 90))], mes)
        _agregar(bd, 'reentrenos', [{'estrategia': 'B', 'meses': f'{sumar_meses(m2, -3)}-{m2}',
                                     'segundos': rng.uniform(200, 260)}], mes)
        _agregar(bd, 'validacion', _validacion(rng, mes), mes)
        _agregar(bd, 'avisos', [{'etapa': 'actualizar', 'detalle': f'{ROTAS[mes]} rota: se neutraliza (NA)'}]
                 if mes in ROTAS else [], mes)
    return bd


def _validacion(rng, mes):
    """Lo que registraría validar.py: clientes (INFO), drift y, en el último mes, problemas."""
    fila = dict(nivel='INFO', chequeo='', variable=None, valor=np.nan, detalle='', neutralizar=False)
    filas = [{**fila, 'chequeo': 'clientes', 'valor': CLIENTES}]
    variables = ['ctrx_quarter', 'mcaja_ahorro', 'mtarjeta_visa_consumo', 'cpayroll_trx', 'mprestamos_personales',
                 'Visa_msaldototal', 'mcuentas_saldo', 'ccomisiones_otras', 'Master_Fvencimiento', 'mactivos_margen']
    for v in rng.choice(variables, size=4 + 2 * (mes == CORRIDAS[-1]), replace=False):
        psi = float(rng.uniform(.10, .45 if mes == CORRIDAS[-1] else .2))
        filas.append({**fila, 'nivel': 'ALERTA' if psi >= .25 else 'INFO', 'chequeo': 'drift', 'variable': v,
                      'valor': psi, 'detalle': f'PSI {psi:.3f} contra 2019'})
    if mes in ROTAS:
        filas.append({**fila, 'nivel': 'ALERTA', 'chequeo': 'rota', 'variable': ROTAS[mes], 'valor': 1.0,
                      'detalle': 'todos los valores en cero', 'neutralizar': True})
    if mes == CORRIDAS[-1]:
        filas += [
                  {**fila, 'nivel': 'ALERTA', 'chequeo': 'columna_faltante', 'variable': 'cseguro_vida',
                   'detalle': 'no viene en el archivo', 'neutralizar': True},
                  {**fila, 'chequeo': 'columna_sobrante', 'variable': 'columna_nueva', 'detalle': 'no se usa'}]
    return filas


def main():
    cfg = cargar_config()
    bd = armar_base(cfg)
    mes = CORRIDAS[-1]
    html = reportar.armar_reporte(bd, cfg, mes, corrida=mes)
    SALIDA.parent.mkdir(exist_ok=True)
    SALIDA.write_text(html, encoding='utf-8')
    if 'const D=' not in html:
        avisos = bd.leer_tabla('avisos')
        print('El dashboard falló y salió el reporte de tablas solo:')
        print(avisos[avisos['etapa'] == reportar.ETAPA]['detalle'].to_string(index=False))
    print(f'Listo: {SALIDA}')


if __name__ == '__main__':
    main()
