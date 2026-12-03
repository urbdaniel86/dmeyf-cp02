"""Construye el estado inicial a partir de 2019. Se corre una vez, o cuando cambian
las features o los modelos.

0. Si datos/competencia_02_crudo.csv.gz no existe, crea la carpeta datos/ y descarga el
   dataset de https://storage.googleapis.com/open-courses/dmeyf2026-9c6f/competencia_02_crudo.csv.gz
   (~680 MB). Si ya existe, no lo vuelve a bajar: este script se corre cada vez que
   cambian las features o los modelos. En la VM, si el dataset ya está en el bucket,
   conviene copiarlo de ahí, que es más rápido.
1. Carga 201901-201912 del dataset completo (datos/) en la base.
2. Calcula la clase de 201901-201910, de una sola vez (la de 201911 y 201912 llega con
   202001 y 202002; la etapa 2 no recalcula las que ya están).
3. Calcula las features de 201901-201912.
4. Calentamiento de cada estrategia activa en config.yaml. Siempre hay 2 meses entre el
   último mes de train y el mes que se testea o predice; la ventana la da
   meses_entrenamiento() de cada modelo (A: 6 meses, B: 4):
   - Test de sep-19: entrena con los meses que terminan en jul-19 y predice sep-19:
     curva, métricas y corte de sep.
   - Predice nov-19: entrena con los meses que terminan en sep-19 y corta con el N de sep.
   - Test de oct-19: entrena hasta ago-19 y predice oct-19: curva, métricas y corte de
     oct. Son los meses de los experimentos, así que tiene que reproducir sus números
     (A 292,3 M · AUC 0,9232 · N 4.091; B 290,1 M · AUC 0,9240 · N 4.011).
   - Predice dic-19: entrena hasta oct-19 y corta con el N de oct. Estos modelos quedan
     vigentes para 2020.
   Las predicciones de nov-19 y dic-19 se guardan para evaluarlas cuando lleguen 202001
   y 202002.
5. El calentamiento se guarda por estrategia, con una huella de su .py: al volver a
   correr, la que no cambió se saltea, una nueva o modificada se rehace entera, y si
   cambian las features se rehacen todas.
6. Guarda todo como snapshot en estado_inicial/, incluidos los modelos entrenados.
"""
