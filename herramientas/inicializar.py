"""Construye el estado inicial a partir de 2019. Se corre una vez, o cuando cambian
las features o los modelos.

0. Crea la carpeta datos/,  descarga el dataset de 
   https://storage.googleapis.com/open-courses/dmeyf2026-9c6f/competencia_02_crudo.csv.gz, 
   y lo copias ahí. 
1. Carga 201901-201912 del dataset completo (datos/) en la base.
2. Calcula la clase de 201901-201910 (la de 201911 y 201912 llega con 202001 y 202002).
3. Calcula las features y entrena los modelos iniciales.
4. Calentamiento: corre el pipeline normal para nov-19 y dic-19, así cuando llega 202001
   ya hay predicciones de nov-19 para evaluar.
5. Guarda todo como snapshot en estado_inicial/.
"""
