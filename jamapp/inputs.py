"""Entradas en vivo: notas (MIDI físico + piano virtual), mezcla de estilos y grabación."""
import datetime
import io
import queue
import threading
import time

import numpy as np

from . import config


class NoteState:
    """Notas sostenidas por fuente. Las notas más cortas que un cuadro (40 ms) no se
    pierden: quedan "enganchadas" hasta que el generador las lee una vez."""

    def __init__(self):
        self.lock = threading.Lock()
        self.held = {}            # fuente -> set de tonos
        self.sustained = set()    # soltadas con el pedal apretado
        self.pedal = False
        self.latched = set()
        self.version = 0

    def on(self, pitch, src="ui"):
        pitch = int(pitch)
        if 0 <= pitch < 128:
            with self.lock:
                self.held.setdefault(src, set()).add(pitch)
                self.sustained.discard(pitch)
                self.latched.add(pitch)
                self.version += 1

    def off(self, pitch, src="ui"):
        pitch = int(pitch)
        with self.lock:
            if pitch in self.held.get(src, ()):
                self.held[src].discard(pitch)
                if self.pedal and src == "midi":
                    self.sustained.add(pitch)
                self.version += 1

    def set_pedal(self, down):
        with self.lock:
            self.pedal = bool(down)
            if not down:
                self.sustained.clear()
            self.version += 1

    def clear(self, src=None):
        with self.lock:
            if src is None:
                self.held.clear(); self.sustained.clear(); self.latched.clear()
            else:
                self.held.pop(src, None)
                if src == "midi":
                    self.sustained.clear()
            self.version += 1

    def _all(self):
        s = set(self.sustained)
        for v in self.held.values():
            s |= v
        return s

    def current(self):
        with self.lock:
            return sorted(self._all())

    def take(self):
        """Para el generador: sostenidas + enganchadas (y limpia el enganche)."""
        with self.lock:
            s = self._all() | self.latched
            self.latched = set()
            return s


class MidiInput:
    """Teclado MIDI físico vía python-rtmidi (mido). Callback directo, sin pasar por el navegador."""

    def __init__(self, notes):
        self.notes, self.port, self.name, self.error = notes, None, None, None

    @staticmethod
    def list_ports():
        try:
            import mido
            return list(dict.fromkeys(mido.get_input_names())), None
        except Exception as e:
            return [], f"MIDI no disponible: {e}"

    def open(self, name):
        self.close()
        if not name:
            return
        try:
            import mido
            self.port = mido.open_input(name, callback=self._on_msg)
            self.name, self.error = name, None
        except Exception as e:
            self.error = f"No pude abrir '{name}': {e}"
            raise RuntimeError(self.error)

    def _on_msg(self, m):
        if m.type == "note_on" and m.velocity > 0:
            self.notes.on(m.note, "midi")
        elif m.type in ("note_off", "note_on"):
            self.notes.off(m.note, "midi")
        elif m.type == "control_change":
            if m.control == 64:
                self.notes.set_pedal(m.value >= 64)
            elif m.control in (120, 123):
                self.notes.clear("midi")

    def close(self):
        if self.port is not None:
            try:
                self.port.close()
            except Exception:
                pass
        self.port = self.name = None
        self.notes.clear("midi")


def decode_audio_clip(data: bytes):
    """bytes de un archivo (wav/flac/ogg/mp3) -> (mono float32, sample_rate). Máx. 60 s."""
    import soundfile as sf
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    x = x.mean(axis=1)[: sr * 60]
    if len(x) < sr // 2:
        raise ValueError("El clip es demasiado corto (mínimo 0,5 s).")
    return x, int(sr)


class StyleMixer:
    """Mezcla de estilos en un hilo aparte para no frenar la generación.

    Cada estilo es un texto o un clip de audio con un peso. Se calcula el embedding
    de MusicCoCa de cada uno (con caché), se promedian por peso y se cuantizan a los
    12 tokens de estilo que consume el modelo. El generador solo lee `tokens`.
    """

    def __init__(self, style_model):
        self.sm = style_model
        self.tokens = None                 # None = estilo enmascarado (el modelo elige)
        self.status = "listo"
        self.error = None
        self.slots = []
        self._txt, self._aud = {}, {}      # cachés: texto -> emb, id de slot -> (nombre, emb)
        self._live = None                  # embedding de la entrada de audio en vivo
        self._cv = threading.Condition()
        self._dirty = False
        self._stop = False
        if style_model is not None:
            threading.Thread(target=self._run, daemon=True).start()

    def set_slots(self, slots):
        clean = []
        for s in slots[:7]:            # 6 estilos + la entrada en vivo
            clean.append({"id": str(s.get("id", len(clean))), "text": str(s.get("text", ""))[:300],
                          "weight": max(0.0, min(2.0, float(s.get("weight", 0)))),
                          "audio": bool(s.get("audio", False)), "live": bool(s.get("live", False))})
        with self._cv:
            self.slots, self._dirty = clean, True
            self._cv.notify()

    def set_audio(self, slot_id, name, samples, sr):
        if self.sm is None:
            raise RuntimeError("El modo demo no tiene modelo de estilos.")
        emb = self.sm.embed_audio(samples, sr).float()
        with self._cv:
            self._aud[str(slot_id)] = (name, emb)
            self._dirty = True
            self._cv.notify()

    def set_live(self, emb, smooth=0.5):
        """Embedding de lo que entra por la interfaz de audio; se suaviza entre actualizaciones."""
        with self._cv:
            if emb is None:
                self._live = None
            else:
                self._live = emb if self._live is None else smooth * self._live + (1 - smooth) * emb
            self._dirty = True
            self._cv.notify()

    def clear_audio(self, slot_id):
        with self._cv:
            self._aud.pop(str(slot_id), None)
            self._dirty = True
            self._cv.notify()

    def audio_names(self):
        return {k: v[0] for k, v in self._aud.items()}

    def close(self):
        with self._cv:
            self._stop = True
            self._cv.notify()

    def _run(self):
        import torch
        torch.set_grad_enabled(False)      # el modo grad es por hilo (ver patches.py)
        while True:
            with self._cv:
                while not self._dirty and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                self._dirty = False
                slots = list(self.slots)
            try:
                self.status = "calculando"
                emb, tot = None, sum(s["weight"] for s in slots if self._usable(s))
                for s in slots:
                    if not self._usable(s):
                        continue
                    if s["live"]:
                        e = self._live
                    elif s["audio"]:
                        e = self._aud[s["id"]][1]
                    else:
                        t = s["text"].strip()
                        e = self._txt.get(t)
                        if e is None:
                            e = self._txt[t] = self.sm.embed(t).float()
                    e = e * (s["weight"] / tot)
                    emb = e if emb is None else emb + e
                self.tokens = None if emb is None else [int(v) for v in self.sm.tokenize(emb)]
                self.status, self.error = "listo", None
            except Exception as e:
                self.status, self.error = "error", f"{type(e).__name__}: {e}"

    def _usable(self, s):
        if s["weight"] <= 0:
            return False
        if s["live"]:
            return self._live is not None
        return (s["id"] in self._aud) if s["audio"] else bool(s["text"].strip())


class LiveInput:
    """Entrada de audio en vivo (p. ej. una batería electrónica por una Focusrite Scarlett).

    Guarda los últimos 10 s de lo que entra y, cada `interval` segundos, calcula su
    embedding de MusicCoCa y lo publica como el estilo "en vivo" del mezclador. El modelo
    (MRT2) NO escucha el audio cuadro a cuadro: toma su carácter como referencia de estilo,
    no se sincroniza con el tempo ni con los golpes.
    """
    WINDOW = 10.0          # segundos que se analizan
    MIN_SECONDS = 2.0
    SILENCE_RMS = 0.003    # ~ -50 dBFS: por debajo no se actualiza el estilo

    def __init__(self, styles, interval=4.0):
        self.styles, self.interval = styles, interval
        self.stream = None
        self.device = self.name = self.error = None
        self.sr = 48000
        self.level = 0.0
        self.status = "apagada"
        self.updated = None            # time.time() de la última actualización del estilo
        self._lock = threading.Lock()
        self._buf = np.zeros(1, np.float32)
        self._n = 0
        self._stop = threading.Event()
        self._thread = None

    def open(self, device):
        from . import audio
        self.close()
        if device is None:
            return
        try:
            sd = audio._sd()
            info = sd.query_devices(device)
            sr = int(info["default_samplerate"])
            self._start(sr, device, info["name"])
            self.stream = sd.InputStream(samplerate=sr, channels=min(2, info["max_input_channels"]),
                                         dtype="float32", device=device, callback=self._cb,
                                         extra_settings=audio.wasapi_settings(device))
            self.stream.start()
        except Exception as e:
            self.close()
            self.error = f"No pude abrir la entrada de audio: {type(e).__name__}: {e}"
            raise RuntimeError(self.error)

    def _start(self, sr, device=None, name="entrada"):
        self.sr, self.device, self.name, self.error = sr, device, name, None
        self._buf, self._n = np.zeros(int(sr * self.WINDOW), np.float32), 0
        self.status = "esperando audio"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(self._stop,), daemon=True)
        self._thread.start()

    def _cb(self, indata, frames, t, status):
        self.feed(indata)

    def feed(self, block):
        """block [n] o [n,canales] float32. Lo llama el callback de audio."""
        x = np.asarray(block, np.float32)
        if x.ndim == 2:
            x = x.mean(axis=1)
        self.level = max(float(np.abs(x).max(initial=0.0)), self.level * 0.8)
        x = x[-len(self._buf):]
        with self._lock:
            i = self._n % len(self._buf)
            k = min(len(x), len(self._buf) - i)
            self._buf[i:i + k] = x[:k]
            self._buf[:len(x) - k] = x[k:]
            self._n += len(x)

    def window(self):
        """Últimos segundos grabados, en orden."""
        with self._lock:
            n, L = self._n, len(self._buf)
            if n < L:
                return self._buf[:n].copy()
            i = n % L
            return np.concatenate([self._buf[i:], self._buf[:i]])

    def tick(self):
        """Analiza la ventana actual y actualiza el estilo en vivo. Devuelve True si lo hizo."""
        x = self.window()
        if len(x) < self.sr * self.MIN_SECONDS:
            return False
        recent = x[-int(self.sr * self.interval):]
        if float(np.sqrt(np.mean(recent ** 2))) < self.SILENCE_RMS:
            self.status = "silencio (se mantiene el último estilo)" if self.updated else "esperando audio"
            return False
        if self.styles.sm is None:
            self.status = "escuchando (el modo demo no analiza estilos)"
            return False
        self.styles.set_live(self.styles.sm.embed_audio(x, self.sr).float())
        self.updated = time.time()
        self.status = "siguiendo lo que tocás"
        return True

    def _run(self, stop):
        while not stop.wait(self.interval):
            try:
                self.tick()
            except Exception as e:
                self.status, self.error = "error", f"{type(e).__name__}: {e}"

    def close(self):
        self._stop.set()
        if self.stream is not None:
            try:
                self.stream.stop(); self.stream.close()
            except Exception:
                pass
        self.stream = self.device = self.name = self.updated = None
        self.level, self.status = 0.0, "apagada"
        self.styles.set_live(None)

    def info(self):
        return {"name": self.name, "device": self.device, "level": round(self.level, 3), "status": self.status,
                "error": self.error, "age": None if self.updated is None else round(time.time() - self.updated, 1)}


class Recorder:
    """Graba a WAV (48 kHz, estéreo, 24 bits) lo mismo que sale del modelo, antes del volumen."""

    def __init__(self):
        self.q = None
        self.path = None
        self.samples = 0
        self.last = None
        self._t = None

    @property
    def active(self):
        return self.q is not None

    def start(self):
        import soundfile as sf
        if self.active:
            return self.path
        config.RECORDINGS_DIR.mkdir(exist_ok=True)
        self.path = config.RECORDINGS_DIR / f"jam-{datetime.datetime.now():%Y%m%d-%H%M%S}.wav"
        f = sf.SoundFile(str(self.path), "w", samplerate=config.SR, channels=2, subtype="PCM_24")
        q = queue.Queue()
        self.samples = 0

        def run():
            with f:
                while True:
                    b = q.get()
                    if b is None:
                        return
                    f.write(b)
        self._t = threading.Thread(target=run, daemon=True)
        self._t.start()
        self.q = q
        return self.path

    def push(self, audio):
        q = self.q
        if q is not None and len(audio):
            q.put(np.array(audio, dtype=np.float32))
            self.samples += len(audio)

    def stop(self):
        q, self.q = self.q, None
        if q is None:
            return None
        q.put(None)
        self._t.join(timeout=10)
        self.last = {"file": self.path.name, "seconds": round(self.samples / config.SR, 1)}
        return self.last
