"""Etapa 2. ACTUALIZAR el estado con el mes M.

1. Neutraliza (NA) las variables que la etapa 1 marcó como rotas. Va antes del FE para
   que los lags y deltas no hereden ceros falsos.
2. Calcula las features de M (ver features.py).
3. Calcula la clase definitiva de M-2, con la lógica de la cátedra:
   - BAJA+2: estaba en M-1 y no está en M
   - BAJA+1: no estaba en M-1 ni está en M
   - CONTINUA: está en M
   Nunca se reescribe.
4. Deja M (crudo y con features) y la clase de M-2 en staging.
"""
