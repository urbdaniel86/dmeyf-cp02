"""Construye el estado inicial a partir de 2019. Se corre una vez, o cuando cambian
las features o los modelos.

Antes de empezar: si ya hay meses de 2020 procesados, frena y pide correr
herramientas/resetear.py. inicializar escribe directo en la base (corrida=None) y no se
puede mezclar con meses que ya procesó correr_pipeline.

0. Dataset: asegurar_dataset() (funciones_comunes) lo descarga de url_dataset (config) a
   rutas.dataset_completo si no está (~700 MB). Si ya existe, no lo vuelve a bajar: este
   script se corre cada vez que cambian las features o los modelos. En la VM, si el
   dataset ya está en el bucket, conviene copiarlo de ahí, que es más rápido.
1. Carga 201901-201912 del dataset completo en la base (crudo), con el mismo formato que
   validar.py les da a los meses de 2020: numero_de_cliente entero, foto_mes, las
   variables en float64 y en el orden de 2019, filas ordenadas por cliente. Si el formato
   difiere, las features de 2019 y de 2020 no coinciden. Arma la referencia de 2019 con
   validar.construir_referencia y la guarda con bd.guardar_referencia().
2. Calcula la clase de 201901-201910, de una sola vez, con calcular_clase (la de 201911 y
   201912 llega con 202001 y 202002; la etapa 2 no recalcula las que ya están).
3. Calcula las features de 201901-201912 con features.calcular (las mismas de
   actualizar.py).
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
   Deja lo mismo que las etapas del pipeline (ver CLAUDE.md, "Qué deja cada etapa"):
   - tabla metricas: los tests de sep-19 y oct-19, con medir_predicciones (como evaluar.py).
   - predicciones/<mes>.parquet de nov-19 y dic-19, para evaluarlas cuando lleguen 202001
     y 202002.
   - tabla decisiones: el corte de nov-19 y de dic-19 (campeon = False para todas, origen =
     el test de donde sale el N).
   El calentamiento es el mismo en fase 1 y en fase 2: nunca hay campeón.
5. El calentamiento se guarda por estrategia, con una huella de su .py y de features.py en
   la tabla calentamientos (estrategia, huella_modelo, huella_features). Al volver a
   correr, la que no cambió se saltea, una nueva o modificada se rehace entera, y si
   cambian las features se rehacen todas. Las filas de una estrategia se reescriben con
   bd.reemplazar_en_tabla, sin duplicar ni tocar las de las otras.
6. Marca 201901-201912 como procesados y guarda todo como snapshot en estado_inicial/
   (bd.guardar_snapshot), incluidos los modelos entrenados.
"""
