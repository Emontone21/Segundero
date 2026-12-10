"""Salida de audio: buffer circular + stream WASAPI a 48 kHz estéreo (sounddevice)."""
import collections
import sys
import threading
import time

import numpy as np

from . import config


class RingBuffer:
    """Buffer circular estéreo. Escribe el hilo de generación, lee el callback de audio.

    Lleva marcas de tiempo (posición absoluta -> instante en que se leyó el
    condicionamiento) para medir la latencia real hasta el parlante, y cuenta cortes
    (underruns): cada vez que el callback pide audio y no hay.
    """

    def __init__(self, seconds=3.0):
        self.cap = int(seconds * config.SR)
        self.buf = np.zeros((self.cap, 2), dtype=np.float32)
        self.lock = threading.Lock()
        self.clear()
        self.underruns = 0

    def clear(self):
        with self.lock:
            self.w = self.r = 0              # posiciones absolutas en muestras
            self.primed = False
            self.marks = collections.deque()
            self.latency_ms = None

    def fill(self):
        return self.w - self.r

    def write(self, audio, marks=()):
        """audio [n,2]; marks: [(offset_en_este_bloque, t_cond)]."""
        n = len(audio)
        if n == 0:
            return
        with self.lock:
            if self.w - self.r + n > self.cap:           # no debería pasar: el generador se frena solo
                self.r = self.w + n - self.cap
            i = self.w % self.cap
            k = min(n, self.cap - i)
            self.buf[i:i + k] = audio[:k]
            if k < n:
                self.buf[:n - k] = audio[k:]
            for off, t in marks:
                self.marks.append((self.w + off, t))
            self.w += n

    def read(self, n, target, out_latency=0.0):
        """Devuelve [n,2]. Rellena con silencio si falta audio y lo cuenta como corte."""
        out = np.zeros((n, 2), dtype=np.float32)
        with self.lock:
            avail = self.w - self.r
            if not self.primed:
                if avail < max(target, n):
                    return out                            # todavía juntando el colchón inicial
                self.primed = True
            k = min(n, avail)
            i = self.r % self.cap
            j = min(k, self.cap - i)
            out[:j] = self.buf[i:i + j]
            if j < k:
                out[j:k] = self.buf[:k - j]
            self.r += k
            if k < n:                                     # corte: se vuelve a juntar colchón
                self.underruns += 1
                self.primed = False
            now = time.perf_counter()
            while self.marks and self.marks[0][0] <= self.r:
                _, t = self.marks.popleft()
                self.latency_ms = (now + out_latency - t) * 1000.0
        return out


def _sd():
    import sounddevice as sd
    return sd


def list_inputs():
    """Dispositivos de entrada (interfaz de audio, micrófono). En Windows solo WASAPI."""
    return _list_devices("max_input_channels", 1, 0, "default_input_device")


def list_outputs():
    """Dispositivos de salida. En Windows solo los de WASAPI."""
    return _list_devices("max_output_channels", 2, 1, "default_output_device")


def wasapi_settings(device):
    """Deja que WASAPI convierta la frecuencia si el dispositivo no está a la pedida."""
    sd = _sd()
    info = sd.query_devices(device)
    if "WASAPI" in sd.query_hostapis(info["hostapi"])["name"]:
        try:
            return sd.WasapiSettings(auto_convert=True)
        except TypeError:
            pass
    return None


def _list_devices(chan_key, min_chans, default_idx, api_default_key):
    try:
        sd = _sd()
        devs, apis = sd.query_devices(), sd.query_hostapis()
    except Exception as e:
        return [], f"Sin backend de audio: {e}"
    wasapi = [i for i, a in enumerate(apis) if "WASAPI" in a["name"]]
    try:
        default = sd.default.device[default_idx]
    except Exception:
        default = -1
    out = []
    for i, d in enumerate(devs):
        if d[chan_key] < min_chans:
            continue
        if sys.platform == "win32" and wasapi and d["hostapi"] not in wasapi:
            continue
        api = apis[d["hostapi"]]
        out.append({"id": i, "name": d["name"], "api": api["name"],
                    "default": i == default or api.get(api_default_key) == i,
                    "samplerate": d["default_samplerate"], "channels": d[chan_key]})
    return out, None


class AudioOutput:
    """Stream de salida real. El callback solo copia del buffer circular."""
    simulated = False

    def __init__(self, ring, device=None, get_target=lambda: 3840, get_volume=lambda: 1.0):
        sd = _sd()
        self.ring, self.get_target, self.get_volume = ring, get_target, get_volume
        self.status_underflows = 0
        if device is None:
            device = sd.default.device[1]
        info = sd.query_devices(device)
        self.device, self.name = device, info["name"]
        extra = wasapi_settings(device)                  # el dispositivo puede no estar a 48 kHz
        self.stream = sd.OutputStream(samplerate=config.SR, channels=2, dtype="float32", device=device,
                                      latency="low", callback=self._cb, extra_settings=extra)
        self.latency = float(self.stream.latency)
        self.stream.start()

    def _cb(self, outdata, frames, t, status):
        if status and status.output_underflow:
            self.status_underflows += 1
        outdata[:] = self.ring.read(frames, self.get_target(), self.latency) * self.get_volume()

    def close(self):
        try:
            self.stream.stop(); self.stream.close()
        except Exception:
            pass


class NullOutput:
    """Consume el buffer a tiempo real sin placa de audio (pruebas y benchmark)."""
    simulated = True
    name = "Sin dispositivo (simulado)"
    device = None
    latency = 0.0
    status_underflows = 0

    def __init__(self, ring, get_target=lambda: 3840, block=480, **_):
        self.ring, self.get_target, self.block = ring, get_target, block
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        t0, done = time.perf_counter(), 0
        while not self._stop.is_set():
            due = int((time.perf_counter() - t0) * config.SR)
            while done + self.block <= due:
                self.ring.read(self.block, self.get_target(), 0.0)
                done += self.block
            time.sleep(0.002)

    def close(self):
        self._stop.set()
        self._t.join(timeout=1)
