"""Seguir el ritmo de una batería en vivo y acompañarla.

MRT2 no escucha audio, así que no puede "seguir" a un baterista por sí solo (eso es
Magenta RealTime 3, que necesita una GPU de 12 GB o más). Lo que sí hace MRT2 es tocar
las notas que se le dan, cuadro a cuadro. Este módulo arma el puente:

  BeatTracker  escucha la entrada de audio, detecta los golpes y estima tempo y fase
               del pulso (autocorrelación + peine de fase + corrección suave tipo PLL).
  Accompanist  con ese reloj, escribe un bajo y unos acordes sobre una progresión y los
               entrega como notas para el cuadro que va a SONAR dentro de `latencia`
               segundos, de modo que caigan sobre el pulso del baterista.

El modelo pone el sonido (según el estilo de texto); el ritmo y la armonía salen de acá.
Compás de 4/4; el primer golpe después de un silencio se toma como el tiempo 1.
"""
import math
import re
import threading

import numpy as np

ENV_HZ = 100            # muestras por segundo de la envolvente de ataques
BEATS = 4               # tiempos por compás


class BeatTracker:
    WIN_S = 8.0         # historia que se analiza
    COMP_S = 0.001      # ajuste del retraso propio del detector, calibrado con golpes sintéticos
    ONSET_RMS = 3e-3    # ~ -50 dBFS: por debajo no se cuenta como golpe
    LOCK_AFTER_S = 3.0  # tiempo mínimo tocando antes de estimar el tempo
    BPM_MIN, BPM_MAX = 60.0, 200.0

    def __init__(self, sr):
        self.sr = int(sr)
        self.hop = max(1, round(self.sr / ENV_HZ))
        self.dt = self.hop / self.sr
        self.nfft = 1 << int(math.ceil(math.log2(self.hop * 2)))
        self.window = np.hanning(self.nfft).astype(np.float32)
        f = np.fft.rfftfreq(self.nfft, 1 / self.sr)
        self.band = (f >= 40) & (f <= 1500)          # bombo, redoblante y toms; deja afuera los platillos
        self.n = int(self.WIN_S * ENV_HZ)
        self.prefer_bpm, self.prefer_sigma = 110.0, 1.0
        self._smooth = np.hanning(7) / np.hanning(7).sum()
        self.lock = threading.Lock()
        self._t0 = None                              # reloj de muestras -> tiempo
        self._nsamp = 0
        self.reset()

    def reset(self):
        """Vuelve a "esperando": el próximo golpe será el tiempo 1."""
        with self.lock:
            self._pending = np.zeros(0, np.float32)
            self._tail = np.zeros(self.nfft, np.float32)
            self._prev = 0.0
            self.env = np.zeros(self.n, np.float64)
            self._env_count = 0
            self._env_time = None                    # instante de la última muestra de la envolvente
            self._peak = 0.0
            self._f1 = self._f2 = 0.0
            self.first_onset = self.last_onset = None
            self.onsets = 0
            self.clock = None                        # (t0, b0, P): tiempo(t) = b0 + (t - t0) / P
            self.entry = None                        # tiempo (múltiplo de 4) en que entra el acompañamiento
            self.confidence = 0.0
            self._cand = None
            self._agree = 0
            self._dev = 0
            self._since = 0

    # ---- entrada de audio ------------------------------------------------
    def feed(self, x, t_end):
        """x: mono float32; t_end: instante (perf_counter) de la última muestra del bloque."""
        x = np.asarray(x, np.float32)
        with self.lock:
            self._nsamp += len(x)
            est = None if self._t0 is None else self._t0 + self._nsamp / self.sr
            if est is None or abs(t_end - est) > 0.25:           # arranque o salto del reloj
                self._t0 = t_end - self._nsamp / self.sr
            else:
                self._t0 += 0.02 * (t_end - est)                 # filtra el temblor del callback
            base = self._t0 + (self._nsamp - len(x) - len(self._pending)) / self.sr
            buf = np.concatenate([self._pending, x]) if len(self._pending) else x
            i = 0
            while i + self.hop <= len(buf):
                self._frame(buf[i:i + self.hop], base + (i + self.hop) / self.sr)
                i += self.hop
            self._pending = buf[i:].copy()

    def _frame(self, hop, t):
        self._tail = np.concatenate([self._tail[self.hop:], hop])
        mag = np.log1p(50.0 * np.abs(np.fft.rfft(self._tail * self.window))[self.band])
        flux = float(np.maximum(mag - self._prev, 0.0).sum())
        self._prev = mag
        loud = float(np.sqrt(np.mean(self._tail[-2 * self.hop:] ** 2))) > self.ONSET_RMS
        if not loud:
            flux = 0.0                                           # ruido de fondo: no cuenta
        self.env = np.roll(self.env, -1)
        self.env[-1] = flux
        self._env_count += 1
        self._env_time = t
        # detección de golpes: máximo local por encima de un umbral relativo al pico reciente
        self._peak = max(self._peak * (1 - self.dt / 4.0), flux)
        f0, f1, f2 = flux, self._f1, self._f2
        if f1 > f2 and f1 >= f0 and f1 > max(0.3 * self._peak, 2.0):         # f1 = 0 si no había señal
            ton = t - self.dt - self.COMP_S
            if self.last_onset is None or ton - self.last_onset > 0.05:
                if self.first_onset is None:
                    self.first_onset = ton
                self.last_onset = ton
                self.onsets += 1
        self._f2, self._f1 = f1, f0
        self._since += 1
        if self._since >= ENV_HZ // 4:                           # 4 veces por segundo
            self._since = 0
            self._update(t)

    # ---- tempo y fase ----------------------------------------------------
    def _estimate(self, now):
        """Devuelve (P, fase, confianza) o None. fase en [0,1): fracción de P en que cae el pulso."""
        n = int(min(self.n, (now - self.first_onset) * ENV_HZ + 20))
        if n < self.LOCK_AFTER_S * ENV_HZ:
            return None
        # suavizar ~50 ms: tolera períodos que no caen justo en la grilla de 10 ms y el pulso humano
        o = np.convolve(self.env[-n:], self._smooth, "same")
        o = o - o.mean()
        ac0 = float(o @ o)
        if ac0 <= 0:
            return None
        ac = np.correlate(o, o, "full")[n - 1:] / np.arange(n, 0, -1) / (ac0 / n)
        top = int(n * 0.8)
        lo = int(60.0 / self.BPM_MAX / self.dt)
        hi = min(int(math.ceil(60.0 / self.BPM_MIN / self.dt)), (top - 1) // 2)
        if hi <= lo + 2:
            return None
        lags = np.arange(lo, hi + 1)
        # peine: un pulso verdadero se repite también a 2, 3 y 4 veces su período; eso descarta
        # la corchea y la negra con puntillo, que solo coinciden cada dos
        acc, cnt = np.zeros(len(lags)), np.zeros(len(lags))
        for m in (1, 2, 3, 4):
            idx = lags * m
            ok = idx < top
            acc[ok] += ac[idx[ok]]
            cnt[ok] += 1
        bpm = 60.0 / (lags * self.dt)
        score = acc / cnt * np.exp(-0.5 * (np.log2(bpm / self.prefer_bpm) / self.prefer_sigma) ** 2)
        k = int(np.argmax(score))
        if self.prefer_sigma >= 0.5:
            # entre candidatos casi igual de buenos (el pulso y su doble duración), el más rápido
            for j in range(len(lags)):
                a, b = max(0, j - 2), min(len(lags), j + 3)
                if score[j] >= 0.85 * score[k] and score[j] >= score[a:b].max():
                    k = j
                    break
        lag, conf = int(lags[k]), float(ac[lags[k]])
        # afinar el período con un múltiplo alto (más resolución) e interpolación parabólica
        period = float(lag)
        for m in (4, 3, 2, 1):
            c = m * lag
            if c + m + 2 < int(n * 0.7):
                a, b = c - m - 1, c + m + 2
                j = a + int(np.argmax(ac[a:b]))
                if 0 < j < len(ac) - 1:
                    y0, y1, y2 = ac[j - 1], ac[j], ac[j + 1]
                    d = y0 - 2 * y1 + y2
                    j = j + (0.5 * (y0 - y2) / d if d < 0 else 0.0)
                period = j / m
                break
        P = period * self.dt
        # fase: histograma circular de la envolvente, con más peso a lo reciente
        m = int(min(n, 6 * ENV_HZ))
        w = self.env[-m:]
        times = self._env_time - self.dt * np.arange(m - 1, -1, -1) - self.dt - self.COMP_S
        rec = np.exp(-(now - times) / 3.0)
        nb = 96
        ph = np.mod(times / P, 1.0)
        hist = np.bincount((ph * nb).astype(int) % nb, weights=w * rec, minlength=nb)
        ker = np.array([1, 2, 3, 2, 1], float)
        sm = sum(np.roll(hist, s - 2) * ker[s] for s in range(5))
        pk = int(np.argmax(sm))
        idx = (pk + np.arange(-3, 4)) % nb
        ww = hist[idx] + 1e-9
        phase = ((pk + float((np.arange(-3, 4) * ww).sum() / ww.sum()) + 0.5) / nb) % 1.0
        return P, phase, conf

    def _update(self, now):
        if self.first_onset is None:
            return
        est = self._estimate(now)
        if est is None:
            return
        P_m, phase, conf = est
        P_est = P_m                                              # período de la grilla medida (para la fase)
        self.confidence = conf
        if conf < 0.12:
            self._cand, self._agree = None, 0
            return
        if self.clock is None:                                   # enganchar: tres estimaciones seguidas parecidas
            self._agree = self._agree + 1 if (self._cand is not None and abs(P_m / self._cand - 1) < 0.04) else 0
            if self._agree >= 2 and self.onsets >= 4:
                self._anchor_first(now, P_m, phase)
            self._cand = P_m
            return
        t0, b0, P = self.clock
        ratio = P_m / P
        for mult in (0.5, 2.0):                                  # el doble o la mitad es el mismo pulso
            if abs(ratio / mult - 1) < 0.08:
                P_m, ratio = P_m / mult, ratio / mult
        b_now = b0 + (now - t0) / P
        if abs(ratio - 1) < 0.08:
            self._dev = 0
            P_new = P + 0.3 * (P_m - P)
            alpha = 0.3
        else:
            self._dev += 1
            if self._dev < 6:                                    # hasta 1,5 s sigue con el tempo anterior
                return
            self._dev = 0
            if now - self.first_onset < 12.0:                    # recién arrancó: la primera estimación estaba mal
                self._anchor_first(now, P_est, phase)
                return
            P_new, alpha = P_m, 1.0                              # cambio de tempo: salta
        # error de fase: pulso medido contra el del reloj, en segundos, dentro de ±P/2
        mod = min(P_est, P_new)                                  # la grilla medida puede ser el doble o la mitad
        since_meas = ((now - phase * P_est) % P_est) % mod
        since_clock = ((b_now % 1.0) * P_new) % mod
        err = (since_meas - since_clock + mod / 2) % mod - mod / 2
        self.clock = (now, b_now + alpha * err / P_new, P_new)

    def _anchor_first(self, now, P, phase):
        """Arma el reloj con el pulso más cercano al primer golpe como tiempo 0 (el 1 del compás)
        y elige en qué comienzo de compás entra el acompañamiento."""
        grid = (math.floor(self.first_onset / P) + phase) * P
        t0 = grid + round((self.first_onset - grid) / P) * P
        self.clock = (t0, 0.0, P)
        pos = (now + 0.3 - t0) / P                               # margen para la latencia de salida
        self.entry = float(math.ceil(pos / BEATS) * BEATS)
        self._dev = 0

    # ---- lectura (desde otros hilos) --------------------------------------
    def prefer(self, factor):
        """El usuario dice que el tempo real es el doble (2.0) o la mitad (0.5) del detectado."""
        with self.lock:
            if self.clock is None:
                return
            t0, b0, P = self.clock
            self.prefer_bpm, self.prefer_sigma = 60.0 / P * factor, 0.3
            now = self._env_time
            b_now = (b0 + (now - t0) / P) * factor
            self.clock = (now, b_now, P / factor)
            self.entry = float(math.ceil(b_now / BEATS) * BEATS)

    def anchor(self, now):
        """El pulso más cercano a `now` pasa a ser el tiempo 1 del compás."""
        with self.lock:
            if self.clock is None:
                return
            t0, b0, P = self.clock
            b = b0 + (now - t0) / P
            shift = round(b) % BEATS
            self.clock = (t0, b0 - shift, P)
            if self.entry is not None:
                self.entry = float(math.ceil((b - shift) / BEATS) * BEATS)

    def snapshot(self, now):
        clock, entry, last, first = self.clock, self.entry, self.last_onset, self.first_onset
        if clock is None:
            state = "esperando" if first is None or (last is not None and now - last > 3.0) else "escuchando"
            return {"state": state, "clock": None, "entry": None, "bpm": None, "last_onset": last}
        return {"state": "siguiendo", "clock": clock, "entry": entry, "bpm": 60.0 / clock[2], "last_onset": last}

    def stale(self, now):
        """True si el baterista dejó de tocar (o tocó algo y nunca se llegó a enganchar)."""
        last, clock = self.last_onset, self.clock
        if last is None:
            return False
        limit = 3.0 if clock is None else max(2.5, 6 * clock[2])
        return now - last > limit


# ---------------------------------------------------------------------------
# Acordes y patrones
# ---------------------------------------------------------------------------
_ES = {"do": 0, "re": 2, "mi": 4, "fa": 5, "sol": 7, "la": 9, "si": 11}
_EN = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
_QUAL = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11),
         "dim": (0, 3, 6), "sus4": (0, 5, 7), "sus2": (0, 2, 7), "5": (0, 7), "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9)}
_CHORD = re.compile(r"^(sol|do|re|mi|fa|la|si|[a-g])([#b♯♭]?)(.*)$", re.I)


def parse_chords(text):
    """"Am F C G" o "Lam Fa Do Sol" -> [(nombre, tónica 0-11, intervalos)]. Un acorde por compás."""
    out = []
    for tok in re.split(r"[\s|,;\-–]+", text.strip()):
        if not tok:
            continue
        m = _CHORD.match(tok)
        if not m:
            raise ValueError(f"No entiendo el acorde «{tok}».")
        name, acc, q = m.group(1).lower(), m.group(2), m.group(3).strip()
        pc = (_ES.get(name, _EN.get(name)) + {"#": 1, "♯": 1, "b": -1, "♭": -1, "": 0}[acc]) % 12
        if q in ("M", "maj", "Maj"):
            q = ""
        elif q in ("M7", "Maj7", "Δ", "maj7"):
            q = "maj7"
        else:
            q = q.lower().replace("min", "m").replace("-", "m")
            q = {"mi": "m", "sus": "sus4", "mmaj7": "m7", "°": "dim", "o": "dim"}.get(q, q)
        if q not in _QUAL:
            raise ValueError(f"No conozco el tipo de acorde «{tok}». Usá por ejemplo Am, C, G7, Dm7, Fmaj7.")
        out.append((tok, pc, _QUAL[q]))
    if not out:
        raise ValueError("Escribí al menos un acorde, por ejemplo: Am F C G")
    return out[:32]


# (inicio en tiempos, duración en tiempos, grado: R tónica / 5 quinta / 8 octava)
BASS_PATTERNS = {
    "ninguno": [],
    "redondas": [(0, 4, "R")],
    "blancas": [(0, 2, "R"), (2, 2, "R")],
    "negras": [(0, 1, "R"), (1, 1, "R"), (2, 1, "R"), (3, 1, "5")],
    "corcheas": [(i / 2, 0.5, "R") for i in range(8)],
    "sincopado": [(0, 1.5, "R"), (1.5, 0.5, "R"), (2, 1, "5"), (3, 0.5, "R"), (3.5, 0.5, "8")],
}
COMP_PATTERNS = {
    "ninguno": [],
    "sostenidos": [(0, 4)],
    "2y4": [(1, 0.5), (3, 0.5)],
    "contratiempo": [(0.5, 0.5), (1.5, 0.5), (2.5, 0.5), (3.5, 0.5)],
    "negras": [(i, 0.5) for i in range(4)],
}


def bass_pitch(pc, degree="R"):
    p = 28 + (pc - 4) % 12                  # Mi1 (28) .. Re#2 (39): registro de bajo
    return p + {"R": 0, "5": 7, "8": 12}[degree]


def chord_pitches(pc, intervals):
    base = 60 + pc - (12 if pc > 6 else 0)  # tónica entre Fa#3 y Fa#4
    return [base + i for i in intervals]


class Accompanist:
    """Convierte el reloj del BeatTracker en notas para el cuadro que va a sonar."""
    GAP_S = 0.09            # silencio antes de repetir una nota, para que el modelo marque el ataque

    def __init__(self, get_tracker):
        self.get_tracker = get_tracker
        self.enabled = False
        self.chords_text = "Am F C G"
        self.chords = parse_chords(self.chords_text)
        self.bass, self.comp = "negras", "sostenidos"
        self.offset_ms = 0.0
        self.error = None
        self.info = {"state": "apagado"}

    def configure(self, **kw):
        if "chords" in kw:
            try:
                self.chords = parse_chords(str(kw["chords"]))
                self.chords_text, self.error = str(kw["chords"]), None
            except ValueError as e:
                self.error = str(e)
        if kw.get("bass") in BASS_PATTERNS:
            self.bass = kw["bass"]
        if kw.get("comp") in COMP_PATTERNS:
            self.comp = kw["comp"]
        if "offset_ms" in kw:
            self.offset_ms = max(-200.0, min(200.0, float(kw["offset_ms"])))
        if "enabled" in kw:
            self.enabled = bool(kw["enabled"])
            if not self.enabled:
                self.info = {"state": "apagado"}

    def settings(self):
        return {"enabled": self.enabled, "chords": self.chords_text, "bass": self.bass, "comp": self.comp,
                "offset_ms": self.offset_ms, "bass_patterns": list(BASS_PATTERNS), "comp_patterns": list(COMP_PATTERNS)}

    def notes_at(self, rel, P):
        """rel: tiempos desde que entró el acompañamiento; P: segundos por tiempo."""
        bar = int(rel // BEATS)
        x = rel - bar * BEATS + 0.02 / P                    # medio cuadro: redondea al cuadro más cercano
        name, pc, intervals = self.chords[bar % len(self.chords)]
        gap = self.GAP_S / P
        notes = set()
        for start, dur, deg in BASS_PATTERNS[self.bass]:
            if start <= x < start + max(dur - gap, 0.04 / P):
                notes.add(bass_pitch(pc, deg))
        for start, dur in COMP_PATTERNS[self.comp]:
            if start <= x < start + max(dur - gap, 0.04 / P):
                notes.update(chord_pitches(pc, intervals))
        return notes, bar, name

    def frame(self, now, latency_s):
        """Notas y compuerta (0 = silencio, 1 = suena) para el cuadro que sonará en now + latencia."""
        tr = self.get_tracker()
        if tr is None:
            self.info = {"state": "sin entrada"}
            return set(), 0.0
        if tr.stale(now):
            tr.reset()
        s = tr.snapshot(now)
        if s["clock"] is None:
            self.info = {"state": s["state"]}
            return set(), 0.0
        t0, b0, P = s["clock"]
        pos = b0 + (now + latency_s - self.offset_ms / 1000.0 - t0) / P
        rel = pos - s["entry"]
        if rel < 0:
            self.info = {"state": "entrando", "bpm": s["bpm"], "in_beats": -rel}
            return set(), 0.0
        notes, bar, name = self.notes_at(rel, P)
        self.info = {"state": "siguiendo", "bpm": s["bpm"], "bar": bar + 1, "beat": int(rel % BEATS) + 1, "chord": name}
        return notes, 1.0


# ---------------------------------------------------------------------------
# Batería sintética (pruebas y --sim-drummer)
# ---------------------------------------------------------------------------
ROCK = {"kick": [0, 2], "snare": [1, 3], "hat": [i / 2 for i in range(8)]}


def synth_drums(sr, beat_times, seed=0, hats=True, pattern=None):
    """Audio mono de una batería sintética. beat_times: instantes (s, desde 0) de cada
    tiempo; pattern: posiciones dentro del compás (en tiempos) de bombo, redoblante y
    hi-hat. Por defecto: bombo en 1 y 3, redoblante en 2 y 4, hi-hat en corcheas."""
    rng = np.random.default_rng(seed)
    beat_times = np.asarray(beat_times, float)
    pattern = dict(pattern or ROCK)
    if not hats:
        pattern["hat"] = []
    n = int((beat_times[-1] + 1.0) * sr)
    y = np.zeros(n, np.float32)
    idx = np.arange(len(beat_times), dtype=float)
    tk = np.arange(int(0.25 * sr)) / sr
    ts = np.arange(int(0.18 * sr)) / sr
    th = np.arange(int(0.04 * sr)) / sr
    kick = np.sin(2 * np.pi * (45 * tk + 40 * (1 - np.exp(-tk * 30)) / 30)) * np.exp(-tk * 18) * 0.9

    def sound(kind):
        if kind == "kick":
            return kick
        if kind == "snare":
            return 0.5 * rng.standard_normal(len(ts)) * np.exp(-ts * 28) + 0.4 * np.sin(2 * np.pi * 190 * ts) * np.exp(-ts * 22)
        return np.diff(rng.standard_normal(len(th)), prepend=0) * np.exp(-th * 120) * 0.15   # diferencia = pasa-altos
    for bar in range(len(beat_times) // BEATS + 1):
        for kind, places in pattern.items():
            for x in places:
                b = bar * BEATS + x
                if b > len(beat_times) - 1:
                    continue
                i = int(round(float(np.interp(b, idx, beat_times)) * sr))
                sig = sound(kind).astype(np.float32)
                if 0 <= i < n:
                    k = min(len(sig), n - i)
                    y[i:i + k] += sig[:k]
    return np.clip(y, -1, 1)
