"""El bibliotecario: único lugar que lee y escribe el estado. Ninguna etapa abre
archivos por su cuenta.

Qué hay en estado/:
- <categoria>/<yyyymm>.parquet: un archivo por mes. Categorías: crudo (el mes tal como
  entra al FE, con las variables rotas ya neutralizadas), features (crudo + lags y deltas)
  y predicciones.
- tablas/<nombre>.parquet: tablas que crecen mes a mes (clases, validacion, metricas,
  decisiones, …). Cada fila lleva mes_corrida: el mes cuya corrida la escribió.
- referencia.json: lo que se considera "normal" según 2019 (columnas, tasas de ceros y
  nulos, bins para el PSI). La escribe inicializar.py.
- registro.json: los meses ya procesados.
- staging/<yyyymm>/: la corrida en curso (ver abajo).
- commits/<yyyymm>.json y respaldos/<yyyymm>/: qué escribió el commit de cada mes y lo que
  pisó, para poder deshacerlo (resetear.py --deshacer / --hasta).
Los modelos entrenados (.txt de LightGBM) van en modelos/entrenados/<estrategia>/, uno por
semilla (semilla_0.txt, semilla_1.txt, ...). Un reentreno durante la corrida queda en
staging/<yyyymm>/modelos/<estrategia>/ y reemplaza a los vigentes recién en el commit.

Checkpoint: durante la corrida del mes M, todo se escribe en estado/staging/M/ con la
misma estructura, y cada etapa deja una marca <etapa>.ok al terminar. Al leer, lo que
está en staging tapa a lo de la base. El commit pasa todo a la base y, como último paso,
anota M en registro.json: si se corta en el medio, el mes no figura procesado, y volver a
hacer el commit da el mismo resultado.

Las herramientas (inicializar.py) escriben directo en la base pasando corrida=None.
Si se cambia el formato (por ejemplo, parquet por duckdb), se cambia solo este archivo.
"""
import json
import os
import shutil

import lightgbm as lgb
import pandas as pd

from herramientas.funciones_comunes import ruta

# Categorías que solo sirven dentro de la corrida y no pasan a la base en el commit.
# recibido: el csv del mes tal como llegó, ya leído y tipado por validar
# salidas: output y reporte del mes; el commit los publica en output/ y reportes/
CATEGORIAS_TEMPORALES = {'recibido', 'salidas'}

# Carpetas de salida (claves de rutas en config.yaml)
DESTINOS_SALIDA = ('output', 'reportes')


class BaseDatos:

    def __init__(self, cfg):
        self.estado = ruta(cfg, 'estado')
        self.staging = ruta(cfg, 'staging')
        self.modelos = ruta(cfg, 'modelos_entrenados')
        self.estado_inicial = ruta(cfg, 'estado_inicial')
        self.salidas = {destino: ruta(cfg, destino) for destino in DESTINOS_SALIDA}

    def _raiz(self, corrida):
        return self.staging / str(corrida) if corrida else self.estado

    # ------------------------------------------------------------------ registro de meses

    def meses_procesados(self):
        """Meses ya procesados (incluye los de 2019 que cargó inicializar), ordenados."""
        archivo = self.estado / 'registro.json'
        if not archivo.exists():
            return []
        return sorted(json.loads(archivo.read_text(encoding='utf-8')))

    def ultimo_mes_procesado(self):
        meses = self.meses_procesados()
        return meses[-1] if meses else None

    def marcar_procesados(self, meses):
        """Anota meses como procesados. Lo usan el commit e inicializar."""
        todos = sorted(set(self.meses_procesados()) | {int(m) for m in meses})
        _escribir_texto(self.estado / 'registro.json', json.dumps(todos))

    # ------------------------------------------------------------------ un archivo por mes

    def escribir_mes(self, categoria, mes, df, corrida=None):
        archivo = self._raiz(corrida) / categoria / f'{mes}.parquet'
        _escribir_parquet(archivo, df)

    def leer_mes(self, categoria, mes, corrida=None, columnas=None):
        """El mes de esa categoría. Con corrida, busca primero en su staging."""
        for raiz in ([self._raiz(corrida)] if corrida else []) + [self.estado]:
            archivo = raiz / categoria / f'{mes}.parquet'
            if archivo.exists():
                return pd.read_parquet(archivo, columns=columnas)
        raise FileNotFoundError(f'No hay {categoria} de {mes}')

    def existe_mes(self, categoria, mes, corrida=None):
        raices = ([self._raiz(corrida)] if corrida else []) + [self.estado]
        return any((r / categoria / f'{mes}.parquet').exists() for r in raices)

    # ------------------------------------------------------------------ tablas acumulativas

    def escribir_tabla(self, nombre, df, corrida=None):
        """Agrega filas a una tabla, con la columna mes_corrida.

        Con corrida, reemplaza lo que esa corrida haya escrito antes en esa tabla (si una
        etapa se vuelve a correr, no duplica filas). Sin corrida, agrega directo a la base.
        """
        df = df.assign(mes_corrida=corrida or 0)
        if corrida:
            _escribir_parquet(self._raiz(corrida) / 'tablas' / f'{nombre}.parquet', df)
        else:
            previo = self._leer_tabla_base(nombre)
            _escribir_parquet(self.estado / 'tablas' / f'{nombre}.parquet',
                              pd.concat([previo, df], ignore_index=True))

    def leer_tabla(self, nombre, corrida=None):
        """La tabla de la base, más lo que la corrida ya escribió en staging."""
        partes = [self._leer_tabla_base(nombre)]
        if corrida:
            archivo = self._raiz(corrida) / 'tablas' / f'{nombre}.parquet'
            if archivo.exists():
                partes.append(pd.read_parquet(archivo))
        partes = [p for p in partes if p is not None]
        return pd.concat(partes, ignore_index=True) if partes else None

    def _leer_tabla_base(self, nombre):
        archivo = self.estado / 'tablas' / f'{nombre}.parquet'
        return pd.read_parquet(archivo) if archivo.exists() else None

    def reemplazar_en_tabla(self, nombre, df, columna, valor):
        """Solo para herramientas: en la tabla de la base, cambia las filas con
        columna == valor por las de df (con mes_corrida 0, como escribir_tabla sin corrida).

        Sirve para rehacer el calentamiento de una sola estrategia (columna='estrategia')
        sin duplicar sus filas ni tocar las de las otras.
        """
        assert (df[columna] == valor).all(), f'df trae filas con {columna} distinto de {valor}'
        previo = self._leer_tabla_base(nombre)
        if previo is not None:
            previo = previo[previo[columna] != valor]
        _escribir_parquet(self.estado / 'tablas' / f'{nombre}.parquet',
                          pd.concat([previo, df.assign(mes_corrida=0)], ignore_index=True))

    # ------------------------------------------------------------------ modelos entrenados

    def guardar_modelos(self, estrategia, modelos, corrida=None):
        """Guarda los lgb.Booster de una estrategia (uno por semilla, en orden) y reemplaza
        los que tenía.

        Con corrida van al staging: un reentreno a mitad de corrida no toca los vigentes, y
        pasan a modelos/entrenados/ en el commit. Sin corrida (inicializar), van directo.
        """
        destino = self._carpeta_modelos(estrategia, corrida)
        temporal = destino.with_name(destino.name + '.tmp')
        shutil.rmtree(temporal, ignore_errors=True)
        temporal.mkdir(parents=True)
        for i, modelo in enumerate(modelos):
            modelo.save_model(str(temporal / f'semilla_{i}.txt'))
        _reemplazar_carpeta(temporal, destino)

    def leer_modelos(self, estrategia, corrida=None):
        """Los lgb.Booster vigentes de la estrategia, en orden de semilla. Con corrida, si la
        estrategia se reentrenó en esta corrida, los del staging."""
        carpetas = ([self._carpeta_modelos(estrategia, corrida)] if corrida else []) + \
                   [self._carpeta_modelos(estrategia)]
        for carpeta in carpetas:
            archivos = sorted(carpeta.glob('semilla_*.txt'), key=lambda a: int(a.stem.split('_')[1]))
            if archivos:
                return [lgb.Booster(model_file=str(a)) for a in archivos]
        raise FileNotFoundError(f'No hay modelos entrenados de {estrategia}')

    def existen_modelos(self, estrategia, corrida=None):
        carpetas = ([self._carpeta_modelos(estrategia, corrida)] if corrida else []) + \
                   [self._carpeta_modelos(estrategia)]
        return any(any(c.glob('semilla_*.txt')) for c in carpetas)

    def _carpeta_modelos(self, estrategia, corrida=None):
        if corrida:
            return self._raiz(corrida) / 'modelos' / estrategia
        return self.modelos / estrategia

    # ------------------------------------------------------------------ referencia de 2019

    def guardar_referencia(self, referencia):
        _escribir_texto(self.estado / 'referencia.json', json.dumps(referencia))

    def leer_referencia(self):
        archivo = self.estado / 'referencia.json'
        if not archivo.exists():
            raise FileNotFoundError('No hay referencia.json: falta correr herramientas/inicializar.py')
        return json.loads(archivo.read_text(encoding='utf-8'))

    # ------------------------------------------------------------------ checkpoint

    def marcar_etapa(self, corrida, etapa):
        _escribir_texto(self._raiz(corrida) / f'{etapa}.ok', '')

    def etapa_terminada(self, corrida, etapa):
        return (self._raiz(corrida) / f'{etapa}.ok').exists()

    def descartar_staging(self, corrida):
        shutil.rmtree(self._raiz(corrida), ignore_errors=True)

    # ------------------------------------------------------------------ salidas del mes

    def escribir_salida(self, corrida, destino, nombre, texto):
        """Deja un archivo de salida (destino: 'output' o 'reportes') en el staging de la
        corrida. Se publica en su carpeta recién en el commit: así nunca queda a la vista
        el output de un mes que no terminó."""
        if destino not in self.salidas:
            raise ValueError(f'Destino de salida desconocido: {destino}')
        archivo = self._raiz(corrida) / 'salidas' / destino / nombre
        archivo.parent.mkdir(parents=True, exist_ok=True)
        temporal = archivo.with_suffix('.tmp')
        temporal.write_bytes(texto.encode('utf-8'))   # bytes: igual en Windows y en Linux
        os.replace(temporal, archivo)

    # ------------------------------------------------------------------ commit

    def commit(self, corrida):
        """Pasa el staging de la corrida a la base y anota el mes como procesado.

        Antes de tocar la base deja un registro (commits/<corrida>.json) de lo que va a
        escribir, y un respaldo (respaldos/<corrida>/) de los archivos y modelos que va a
        pisar: con eso deshacer_ultimo() puede volver atrás el mes.
        """
        origen = self._raiz(corrida)
        registro = self._planear_commit(corrida, origen)
        for nombre in registro['modelos']:
            # Los modelos reentrenados en la corrida reemplazan a los vigentes
            destino = self.modelos / nombre
            temporal = destino.with_name(destino.name + '.tmp')
            shutil.rmtree(temporal, ignore_errors=True)
            shutil.copytree(origen / 'modelos' / nombre, temporal)
            _reemplazar_carpeta(temporal, destino)
        for nombre in registro['tablas']:
            self._agregar_a_tabla_base(nombre, pd.read_parquet(origen / 'tablas' / f'{nombre}.parquet'),
                                       corrida)
        for relativo in registro['archivos']:
            destino = self.estado / relativo
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origen / relativo, destino)
        # Las salidas se publican antes de marcar el mes: si se corta acá, el mes no
        # figura procesado y repetir el commit las vuelve a copiar
        self._publicar_salidas(origen)
        # Último paso: recién acá el mes cuenta como procesado
        self.marcar_procesados([corrida])
        self.descartar_staging(corrida)

    def _publicar_salidas(self, origen):
        """Copia las salidas del staging a output/ y reportes/, sin dejar nunca un archivo
        a medio escribir."""
        for destino, carpeta in self.salidas.items():
            for archivo in sorted((origen / 'salidas' / destino).glob('*')):
                if archivo.suffix == '.tmp':
                    continue
                final = carpeta / archivo.name
                final.parent.mkdir(parents=True, exist_ok=True)
                temporal = final.with_suffix('.tmp')
                shutil.copy2(archivo, temporal)
                os.replace(temporal, final)

    def _planear_commit(self, corrida, origen):
        """El registro de lo que el commit escribe, con respaldo de lo que pisa. Si un commit
        anterior de la misma corrida se cortó, reusa su registro: la base ya puede tener
        cosas nuevas, y respaldarlas de nuevo perdería las viejas."""
        archivo_registro = self.estado / 'commits' / f'{corrida}.json'
        if archivo_registro.exists():
            return json.loads(archivo_registro.read_text(encoding='utf-8'))
        respaldo = self.estado / 'respaldos' / str(corrida)
        shutil.rmtree(respaldo, ignore_errors=True)
        registro = {'modelos': [], 'tablas': [], 'archivos': [], 'pisados': []}
        for carpeta in sorted(p for p in origen.iterdir() if p.is_dir()):
            if carpeta.name in CATEGORIAS_TEMPORALES:
                continue
            if carpeta.name == 'modelos':
                for m in sorted(p for p in carpeta.iterdir() if p.is_dir() and not p.name.endswith('.tmp')):
                    registro['modelos'].append(m.name)
                    if (self.modelos / m.name).exists():
                        shutil.copytree(self.modelos / m.name, respaldo / 'modelos' / m.name)
            elif carpeta.name == 'tablas':
                registro['tablas'] += [a.stem for a in sorted(carpeta.glob('*.parquet'))]
            else:
                for a in sorted(carpeta.glob('*.parquet')):
                    relativo = f'{carpeta.name}/{a.name}'
                    registro['archivos'].append(relativo)
                    if (self.estado / relativo).exists():
                        registro['pisados'].append(relativo)
                        (respaldo / 'archivos' / carpeta.name).mkdir(parents=True, exist_ok=True)
                        shutil.copy2(self.estado / relativo, respaldo / 'archivos' / relativo)
        _escribir_texto(archivo_registro, json.dumps(registro))
        return registro

    def deshacer_ultimo(self):
        """Vuelve la base a como estaba antes del commit del último mes procesado, y
        devuelve ese mes. Solo se pueden deshacer meses procesados por correr_pipeline (los
        que tienen registro de commit): los de 2019 que cargó inicializar, no.

        Si se corta en el medio, se vuelve a llamar: el mes sigue figurando procesado hasta
        el último paso, y cada paso da lo mismo si se repite.
        """
        mes = self.ultimo_mes_procesado()
        archivo_registro = self.estado / 'commits' / f'{mes}.json'
        if mes is None or not archivo_registro.exists():
            raise ValueError(f'{mes} no tiene registro de commit: no se puede deshacer')
        registro = json.loads(archivo_registro.read_text(encoding='utf-8'))
        respaldo = self.estado / 'respaldos' / str(mes)

        for nombre in registro['modelos']:
            if (respaldo / 'modelos' / nombre).exists():
                temporal = self.modelos / f'{nombre}.tmp'
                shutil.rmtree(temporal, ignore_errors=True)
                shutil.copytree(respaldo / 'modelos' / nombre, temporal)
                _reemplazar_carpeta(temporal, self.modelos / nombre)
            else:
                shutil.rmtree(self.modelos / nombre, ignore_errors=True)
        for nombre in registro['tablas']:
            previo = self._leer_tabla_base(nombre)
            if previo is not None:
                _escribir_parquet(self.estado / 'tablas' / f'{nombre}.parquet',
                                  previo[previo['mes_corrida'] != mes])
        for relativo in registro['archivos']:
            if relativo in registro['pisados']:
                shutil.copy2(respaldo / 'archivos' / relativo, self.estado / relativo)
            else:
                (self.estado / relativo).unlink(missing_ok=True)

        # Último paso: recién acá el mes deja de contar como procesado
        _escribir_texto(self.estado / 'registro.json',
                        json.dumps([m for m in self.meses_procesados() if m != mes]))
        archivo_registro.unlink()
        shutil.rmtree(respaldo, ignore_errors=True)
        return mes

    # ------------------------------------------------------------------ snapshot (herramientas)
    # estado_inicial/ tiene dos carpetas: estado/ (sin staging) y modelos/ (los entrenados)

    def existe_snapshot(self):
        return (self.estado_inicial / 'estado' / 'registro.json').exists()

    def guardar_snapshot(self):
        """Solo inicializar.py: copia el estado y los modelos entrenados a estado_inicial/."""
        temporal = self.estado_inicial.with_name(self.estado_inicial.name + '.tmp')
        shutil.rmtree(temporal, ignore_errors=True)
        shutil.copytree(self.estado, temporal / 'estado', ignore=shutil.ignore_patterns('staging'))
        shutil.copytree(self.modelos, temporal / 'modelos', ignore=shutil.ignore_patterns('.gitkeep'))
        _reemplazar_carpeta(temporal, self.estado_inicial)

    def restaurar_snapshot(self):
        """Solo resetear.py: tira el estado y los modelos actuales (staging incluido) y los
        reemplaza por los de estado_inicial/."""
        if not self.existe_snapshot():
            raise FileNotFoundError(f'No hay snapshot en {self.estado_inicial}: '
                                    'falta correr herramientas/inicializar.py')
        shutil.rmtree(self.estado, ignore_errors=True)
        shutil.copytree(self.estado_inicial / 'estado', self.estado)
        self._vaciar_modelos()
        shutil.copytree(self.estado_inicial / 'modelos', self.modelos, dirs_exist_ok=True)

    def borrar_todo(self):
        """Solo resetear.py --desde-cero: borra el estado (staging incluido), los modelos
        entrenados y el snapshot de estado_inicial/. Después hay que correr inicializar.py."""
        shutil.rmtree(self.estado, ignore_errors=True)
        self._vaciar_modelos()
        shutil.rmtree(self.estado_inicial, ignore_errors=True)

    def _vaciar_modelos(self):
        # modelos/entrenados/.gitkeep está en git: se vacía la carpeta sin borrarla
        self.modelos.mkdir(parents=True, exist_ok=True)
        for p in self.modelos.iterdir():
            if p.name != '.gitkeep':
                shutil.rmtree(p) if p.is_dir() else p.unlink()

    def _agregar_a_tabla_base(self, nombre, df, corrida):
        # Saca lo que un commit anterior de la misma corrida haya dejado: así repetir el
        # commit no duplica filas
        previo = self._leer_tabla_base(nombre)
        if previo is not None:
            previo = previo[previo['mes_corrida'] != corrida]
        _escribir_parquet(self.estado / 'tablas' / f'{nombre}.parquet',
                          pd.concat([previo, df], ignore_index=True))


# Escrituras atómicas: se escribe a un temporal y se renombra, así un corte a mitad de
# escritura nunca deja un archivo a medias

def _escribir_parquet(archivo, df):
    archivo.parent.mkdir(parents=True, exist_ok=True)
    temporal = archivo.with_suffix('.tmp')
    df.to_parquet(temporal, index=False)
    os.replace(temporal, archivo)


def _escribir_texto(archivo, texto):
    archivo.parent.mkdir(parents=True, exist_ok=True)
    temporal = archivo.with_suffix('.tmp')
    temporal.write_text(texto, encoding='utf-8')
    os.replace(temporal, archivo)


def _reemplazar_carpeta(temporal, destino):
    # Una carpeta no se puede renombrar encima de otra: se borra la vieja y se renombra la
    # nueva. Si se corta justo en el medio, falta la carpeta, pero el staging sigue ahí (el
    # mes no figura procesado) y repetir el commit o la etapa la vuelve a armar
    shutil.rmtree(destino, ignore_errors=True)
    os.replace(temporal, destino)
