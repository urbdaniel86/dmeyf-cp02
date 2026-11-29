"""Etapa 1. VALIDAR el archivo del mes M antes de tocar nada.

Chequea:
- El mes: que no esté procesado y que sea el siguiente al último procesado.
- Columnas y tipos contra los esperados (los de 2019).
- Cantidad de clientes contra el mes anterior.
- Variables rotas: todo cero, todo NA, constantes, rangos imposibles.
- Drift contra 2019 (PSI).

Devuelve un resultado por nivel:
- Stop: frena la corrida sin tocar el estado.
- Alerta: lista de variables a neutralizar (NA) en la etapa 2.
- Info: solo se registra.
Todo queda guardado en la base de métricas.
"""
