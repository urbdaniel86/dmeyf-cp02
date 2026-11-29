"""Etapa 3. EVALUAR M-2 Y DECIDIR.

1. Compara las predicciones que cada modelo emitió para M-2 con la clase real de M-2:
   AUC, ganancia en el corte usado, ganancia en cortes vecinos y curva de ganancia.
   Se saltea si todavía no hay predicciones de M-2.
2. Elige el campeón: el modelo cuya predicción va al output.
3. Decide si cada modelo se reentrena, según su estrategia (config.yaml). Si se
   reentrena, usa datos con clase hasta M-2.
4. Define el corte como cantidad de envíos (top N), a partir de las curvas de test.
Guarda métricas, decisiones y modelos nuevos en staging.
"""
