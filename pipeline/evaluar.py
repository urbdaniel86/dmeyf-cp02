"""Etapa 3. EVALUAR M-2 Y DECIDIR.

1. Compara las predicciones que cada estrategia emitió para M-2 con la clase real de M-2:
   curva de ganancia, AUC, corte N y ganancia en ese N. Se saltea si todavía no hay
   predicciones de M-2.
2. Campeón (fase 2): R1 + margen. La retadora pasa a campeona si su ganancia en su N
   supera a la del campeón en su N por más del margen (config: campeon.margen). En la
   fase 1 no hay campeón: cada estrategia sigue su camino.
3. Reentrena las estrategias reentrenables (hoy B) todos los meses, con los meses con
   clase que terminan en M-2. Los modelos nuevos quedan en staging.
4. Define el corte de cada estrategia como cantidad de envíos (top N), a partir de su
   curva de M-2: el N donde es máximo el promedio de la curva en ±ventana envíos
   (config: corte.ventana_vecinos).
Guarda métricas, decisiones y modelos nuevos en staging.
"""
import numpy as np

from herramientas.funciones_comunes import COL_CLASE, COL_CLIENTE

ETAPA = 'evaluar'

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
