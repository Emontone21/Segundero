"""JamSession: hilo de generación + salida de audio + entradas + medidores."""
import collections
import threading
import time

import numpy as np

from . import audio, config
from .engine import DEFAULT_CONTROLS
from .inputs import LiveInput, MidiInput, NoteState, Recorder, StyleMixer
from .rhythm import Accompanist

LIMITS = {"temperature": (0.0, 2.0), "top_k": (1, 1024), "cfg_style": (0.0, 5.0), "cfg_notes": (0.0, 5.0),
          "cfg_drums": (0.0, 5.0), "unmask": (0, 127), "seed": (0, 2**31 - 1), "volume": (0.0, 2.0),
          "buffer_ms": (40, 400)}


class FrameStats:
    def __init__(self, window=250):                 # 250 cuadros = 10 s
        self.times = collections.deque(maxlen=window)
        self.frames = 0
        self.late = 0

    def add(self, ms, n=1):
        for _ in range(n):
            self.times.append(ms)
        self.frames += n
        if ms > config.FRAME_MS:
            self.late += n

    def summary(self):
        if not self.times:
            return {"avg": None, "p95": None, "max": None}
        a = np.fromiter(self.times, dtype=np.float64)
        return {"avg": float(a.mean()), "p95": float(np.percentile(a, 95)), "max": float(a.max())}


class JamSession:
    def __init__(self, engine, output_factory=None):
        self.engine = engine
        self.controls = dict(DEFAULT_CONTROLS)      # se reemplaza entero en cada cambio (lectura sin lock)
        self.notes = NoteState()
        self.midi = MidiInput(self.notes)
        self.styles = StyleMixer(engine.style_model)
        self.live = LiveInput(self.styles)
        self.accomp = Accompanist(lambda: self.live.tracker)
        self.accomp_log = None                       # solo para pruebas: [(instante en que suena, notas)]
        self._acc_notes = set()                      # notas del acompañamiento en el último cuadro (para mostrarlas)
        self.recorder = Recorder()
        self.ring = audio.RingBuffer()
        self.stats = FrameStats()
        self.output = None
        self.output_error = None
        self.device = None
        self.playing = False
        self.error = None
        self._output_factory = output_factory
        self._thread = None
        self._stop = threading.Event()
        self._reset = True
        self._lock = threading.Lock()

    # ---- controles -------------------------------------------------------
    def set_controls(self, **kw):
        c = dict(self.controls)
        for k, v in kw.items():
            if k not in c:
                continue
            if isinstance(c[k], bool):
                v = bool(v)
            else:
                lo, hi = LIMITS[k]
                v = type(c[k])(max(lo, min(hi, float(v))))
            if k == "seed" and v != c[k]:
                self._reset = True
            c[k] = v
        self.controls = c

    def reset(self):
        self._reset = True

    def target_samples(self):
        return int(self.controls["buffer_ms"] * config.SR / 1000)

    # ---- transporte ------------------------------------------------------
    def _open_output(self, device):
        kw = dict(get_target=self.target_samples, get_volume=lambda: self.controls["volume"])
        if self._output_factory is not None:
            return self._output_factory(self.ring, **kw)
        try:
            out = audio.AudioOutput(self.ring, device=device, **kw)
            self.output_error = None
            return out
        except Exception as e:
            self.output_error = f"No pude abrir la salida de audio ({type(e).__name__}: {e}). Uso salida simulada."
            return audio.NullOutput(self.ring, **kw)

    def play(self, device=None):
        with self._lock:
            if self.playing:
                return
            if device is not None:
                self.device = device
            self.error = None
            self.ring.clear()
            self.ring.underruns = 0
            self.stats = FrameStats()
            self._reset = True
            self._stop.clear()
            self.output = self._open_output(self.device)
            self._thread = threading.Thread(target=self._run, name="generacion", daemon=True)
            self.playing = True
            self._thread.start()

    def stop(self):
        with self._lock:
            if not self.playing:
                return
            self._stop.set()
            self._thread.join(timeout=5)
            self.output.close()
            self.output = None
            self.recorder.stop()
            self.playing = False
            self.notes.clear()

    def set_output(self, device):
        """Cambia el dispositivo; si está sonando, reabre la salida sin frenar el modelo."""
        with self._lock:
            self.device = device
            if self.playing:
                self.output.close()
                self.ring.clear()
                self.output = self._open_output(device)

    def close(self):
        self.stop()
        self.midi.close()
        self.live.close()
        self.styles.close()

    # ---- hilo de generación ----------------------------------------------
    def _run(self):
        if not self.engine.demo:
            from . import patches
            patches.disable_grad()                   # imprescindible: el modo grad es por hilo
        eng, ring = self.engine, self.ring
        tconds = collections.deque()                 # instante de lectura del condicionamiento, por cuadro
        acc = 0
        gate = 0.0 if self.accomp.enabled else 1.0   # compuerta del acompañamiento: 0 = silencio
        try:
            while not self._stop.is_set():
                if self._reset:
                    self._reset = False
                    eng.reset(self.controls["seed"])
                    tconds.clear(); acc = 0
                if ring.fill() >= self.target_samples():
                    time.sleep(0.001)                # colchón lleno: esperar a que el parlante consuma
                    continue
                c = self.controls
                t_cond = time.perf_counter()
                notes, target = self.notes.take(), 1.0
                if not self.accomp.enabled:
                    self._acc_notes = set()
                else:
                    # Las notas se piden para el instante en que este cuadro va a SONAR
                    # (ahora + latencia medida hasta el parlante), así caen sobre el pulso.
                    lat = ring.latency_ms
                    lat = (c["buffer_ms"] + 60.0 if lat is None else lat) / 1000.0
                    extra, target = self.accomp.frame(t_cond, lat)
                    notes = notes | extra
                    self._acc_notes = extra
                    if self.accomp_log is not None:
                        self.accomp_log.append((t_cond + lat, extra))
                out = eng.step(c, notes, self.styles.tokens)
                if gate != target or target < 1.0:   # sin música de fondo: rampa de ~120 ms al entrar y salir
                    step = len(out) / config.SR / 0.12
                    g1 = min(target, gate + step) if target > gate else max(target, gate - step)
                    out = out * np.linspace(gate, g1, len(out), dtype=np.float32)[:, None]
                    gate = g1
                ms = (time.perf_counter() - t_cond) * 1000.0 / eng.chunk
                self.stats.add(ms, eng.chunk)
                tconds.extend([t_cond] * eng.chunk)
                # El decodificador entrega con 1 cuadro de retraso: cada 1920 muestras que salen
                # corresponden al cuadro pendiente más viejo. La marca va al INICIO de ese cuadro
                # (ahí suena el ataque de la nota), aunque haya quedado en el bloque anterior.
                marks, end = [], config.FRAME - acc
                while end <= len(out) and tconds:
                    marks.append((end - config.FRAME, tconds.popleft()))
                    end += config.FRAME
                acc = (acc + len(out)) % config.FRAME
                ring.write(out, marks)
                self.recorder.push(out)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error = f"El generador se detuvo: {type(e).__name__}: {e}"

    # ---- medidores -------------------------------------------------------
    def meters(self):
        s = self.stats.summary()
        out = self.output
        lat = self.ring.latency_ms
        return {
            "playing": self.playing, "frame": s, "frames": self.stats.frames, "late": self.stats.late,
            "budget": config.FRAME_MS,
            "parts": {"model": getattr(self.engine, "gen_ms", None), "decoder": getattr(self.engine, "dec_ms", None)},
            "buffer_ms": self.ring.fill() * 1000.0 / config.SR,
            # medida: lectura del condicionamiento -> parlante. Se suma medio cuadro (20 ms) de
            # espera promedio entre que llega la nota y arranca el cuadro siguiente.
            "latency_ms": None if lat is None else lat + config.FRAME_MS / 2,
            "out_latency_ms": None if out is None else out.latency * 1000.0,
            "underruns": self.ring.underruns,
            "vram": self.engine.vram(),
            "notes": sorted(set(self.notes.current()) | (self._acc_notes if self.playing else set())),
            "style": {"status": self.styles.status, "error": self.styles.error,
                      "audio": self.styles.audio_names()},
            "recording": {"active": self.recorder.active,
                          "seconds": round(self.recorder.samples / config.SR, 1) if self.recorder.active else 0,
                          "last": self.recorder.last},
            "output": None if out is None else {"name": out.name, "simulated": out.simulated},
            "error": self.error or self.output_error,
            "midi": {"name": self.midi.name, "error": self.midi.error},
            "input": self.live.info(),
            "accomp": dict(self.accomp.info, error=self.accomp.error, enabled=self.accomp.enabled),
        }
