"""Entradas en vivo: notas (MIDI físico + piano virtual), mezcla de estilos y grabación."""
import datetime
import io
import queue
import threading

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
        self._cv = threading.Condition()
        self._dirty = False
        self._stop = False
        if style_model is not None:
            threading.Thread(target=self._run, daemon=True).start()

    def set_slots(self, slots):
        clean = []
        for s in slots[:6]:
            clean.append({"id": str(s.get("id", len(clean))), "text": str(s.get("text", ""))[:300],
                          "weight": max(0.0, min(2.0, float(s.get("weight", 0)))),
                          "audio": bool(s.get("audio", False))})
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
                    if s["audio"]:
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
        return (s["id"] in self._aud) if s["audio"] else bool(s["text"].strip())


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
