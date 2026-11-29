"""El bibliotecario: único lugar que lee y escribe el estado. Ninguna etapa abre
archivos por su cuenta.

Sabe dónde está cada cosa:
- en estado/: meses crudos y features (parquet por mes), clases conocidas, predicciones de
  todos los modelos por mes, base de métricas y registro de meses procesados
- en modelos/entrenados/: los modelos entrenados (.txt de LightGBM)

Implementa el checkpoint: las etapas escriben en estado/staging/<yyyymm>/, y el commit
pasa todo a la base de una vez al final de la corrida. Si se cambia el formato (por
ejemplo, parquet por duckdb), se cambia solo este archivo.
"""
