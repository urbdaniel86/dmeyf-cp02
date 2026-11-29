"""Modelo A. Copiar este archivo para crear un modelo nuevo (modelo_c.py, ...) y
agregarlo en config.yaml.

Cada modelo tiene la misma forma, así el pipeline los trata a todos igual:
- entrenar: con qué meses, features e hiperparámetros. Guarda el .txt de LightGBM en
  modelos/entrenados/ (a través de pipeline/base_datos.py).
- predecir: carga el .txt y devuelve la probabilidad por cliente.
- debe_reentrenar: la estrategia de reentrenamiento de este modelo.

Estrategia: a definir (provisorio: LightGBM baseline, ventana de 3 meses, reentrena cada mes).
"""
