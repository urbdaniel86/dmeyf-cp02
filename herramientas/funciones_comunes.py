"""Funciones que usan varios archivos del repo (etapas, modelos y herramientas).

Si una función la necesita más de un archivo, va acá y se importa; no se copia. Así hay
una sola versión, y si tiene un error se arregla en un solo lugar.

    from herramientas.funciones_comunes import sumar_meses
"""


def sumar_meses(yyyymm, k):
    """Corre un mes yyyymm k lugares (k negativo va hacia atrás).

    Los meses yyyymm no se pueden sumar directo (201912 + 1 = 201913 no existe): se pasan
    a cantidad de meses, se suma k y se vuelven a yyyymm.
    sumar_meses(201912, 1) -> 202001 · sumar_meses(202001, -2) -> 201911
    """
    total = (yyyymm // 100) * 12 + yyyymm % 100 - 1 + k
    return (total // 12) * 100 + total % 12 + 1
