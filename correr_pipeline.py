"""Procesa el mes que está en input/. Es el comando que se corre en clase.

Busca el único <yyyymm>.csv en input/ y corre las cinco etapas en orden:
validar -> actualizar -> evaluar -> predecir -> reportar.

Checkpoint: cada etapa escribe en estado/staging/<yyyymm>/ y deja una marca al terminar.
Si una corrida anterior del mismo mes se cayó, retoma desde la primera etapa sin marca.
Al final hace el commit: pasa el staging a la base, marca el mes como procesado y mueve
el csv a input/procesados/.

Opciones previstas:
  --desde <etapa>   fuerza a correr desde una etapa (por ejemplo, si se corrigió código)
  --reiniciar-mes   descarta el staging del mes y empieza de cero

Registra el tiempo de cada etapa (límite: 15 minutos por mes).
"""
