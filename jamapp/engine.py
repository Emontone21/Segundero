"""Motores de generación: RealEngine (Magenta RealTime 2 en PyTorch) y DemoEngine.

La lógica de condicionamiento por cuadro de RealEngine.step (vector de notas, onsets,
CFG discretizado, re-encode ante cualquier cambio) está portada de `gpu_stream` en el
app.py del Space magenta-community/magenta-rt-jam (© Google LLC, Apache-2.0).
"""
import math
import time

import numpy as np

from . import config

DEFAULT_CONTROLS = {
    "temperature": 1.1, "top_k": 50,
    "cfg_style": 1.6, "cfg_notes": 2.4, "cfg_drums": 4.0,
    "unmask": 0, "drumless": False, "onsetmode": False,
    "seed": 0, "volume": 1.0, "buffer_ms": 80,
}
OUTPUT_GAIN = 0.5      # misma ganancia que _float_to_int16 del port


def build_note_vector(active, onsets, unmask, onsetmode):
    """Por tono MIDI: -1 enmascarado / 0 apagado / 1 sostenido / 2 ataque / 3 encendido."""
    nvec = []
    for pitch in range(128):
        if pitch in active:
            nvec.append((2 if pitch in onsets else 1) if onsetmode else 3)
        elif unmask >= 127 or (active and any(abs(pitch - h) <= unmask for h in active)):
            nvec.append(0)
        else:
            nvec.append(-1)
    return nvec


class EngineError(RuntimeError):
    pass


class RealEngine:
    demo = False

    def __init__(self, mrt, model="small", mode="eager", chunk=1, warning=None, frame_fn=None):
        import torch
        from magenta_rt.torch import system
        self._torch, self._sys = torch, system
        self.mrt, self.model, self.mode, self.chunk = mrt, model, mode, max(1, int(chunk))
        self.warning = warning
        self.frame_fn = frame_fn           # cuadro entero en una función (ver patches.make_frame_fn)
        self.decode_fn = None              # decodificador compilado y verificado (ver patches.compile_decoder)
        self._tk = None                    # (temperatura, top_k) -> tensores, para no recompilar
        self.gen_ms = self.dec_ms = 0.0    # desglose del último paso: modelo / decodificador de audio
        self.style_model = mrt._style_model
        self.dec, self.dev, self.dt = mrt.model.decoder, mrt.device, mrt.dtype
        self._cuda = str(self.dev).startswith("cuda")
        self.reset(0)

    # ---- carga -----------------------------------------------------------
    @classmethod
    def load(cls, model="small", compile="frame", dtype="bf16", style_device="cuda", chunk=1, log=print):
        """compile: "frame" (cuadro entero, lo más rápido), "steps" (receta original, por pasos)
        u "off" (eager). Si un modo falla se prueba el siguiente y se avisa."""
        from . import patches
        config.add_vendor_to_path()
        import torch
        if not torch.cuda.is_available():
            raise EngineError(
                "PyTorch no ve una GPU CUDA. Revisá el driver de NVIDIA y que torch sea la "
                "versión cu124 (install.bat). En CPU el modelo no llega a tiempo real.")
        ckpt = config.checkpoint_path(model)
        if not ckpt.is_file():
            raise EngineError(
                f"Faltan los pesos: {ckpt}\nConfigurá la variable de entorno HF_TOKEN y "
                f"ejecutá: python -m jamapp.download_weights {model}")
        patches.disable_grad()
        from magenta_rt import paths
        paths.set_magenta_home(config.MODEL_HOME)
        from magenta_rt.torch import MagentaRT2
        from magenta_rt.torch.musiccoca import MusicCoCa
        tdtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        log(f"Cargando MusicCoCa ({style_device}) ...")
        style = MusicCoCa(device=style_device)
        log(f"Cargando mrt2_{model} ({dtype}, cuda) ...")
        mrt = MagentaRT2(size=f"mrt2_{model}", device="cuda", dtype=tdtype, style_model=style)
        patches.tune_backend()
        compile = {True: "frame", False: "off"}.get(compile, compile)
        eng, warning = None, None
        for mode in {"frame": ["frame", "steps"], "steps": ["steps"]}.get(compile, []):
            try:
                log(f"Compilando con torch.compile, modo {mode} (1-3 min la primera vez) ...")
                patches.uncompile_steps(mrt)
                if mode == "frame":
                    eng = cls(mrt, model, "compiled-frame", chunk, frame_fn=patches.compile_frame(mrt))
                else:
                    patches.compile_steps(mrt)
                    eng = cls(mrt, model, "compiled", chunk)
                eng.warm(full=True, log=log)
                break
            except Exception as e:                       # no bajar la calidad en silencio: avisar
                eng = None
                patches.uncompile_steps(mrt)
                hint = ("Falta Triton: ejecutá  .venv\\Scripts\\python -m pip install \"triton-windows<3.3\"  "
                        if "triton" in str(e).lower() else "")
                warning = f"torch.compile (modo {mode}) falló ({type(e).__name__}: {str(e)[:200]}). {hint}"
                log("ATENCIÓN: " + warning)
        if eng is None:
            eng = cls(mrt, model, "eager", chunk)
            eng.warm(full=False, log=log)
            warning = (warning or "") + "Modo eager (sin compilar): varias veces más lento, NO es tiempo real."
        else:
            if warning:
                warning += f"Uso el modo {eng.mode}. "
            try:
                log("Compilando y verificando el decodificador de audio ...")
                eng.decode_fn, err = patches.compile_decoder(mrt, chunk=eng.chunk)
                log(f"  decodificador compilado, coincide con el original (diferencia máxima {err:.4f}).")
                eng.warm(full=False, log=log)
            except Exception as e:
                eng.decode_fn = None
                msg = f"No pude compilar el decodificador de audio ({type(e).__name__}: {str(e)[:160]}); uso el original."
                log("ATENCIÓN: " + msg)
                warning = (warning or "") + msg
        eng.warning = warning
        style.embed("warmup")
        return eng

    def warm(self, full=True, log=print):
        """Recorre el mismo camino que se usa al tocar, para compilar todo antes de servir
        audio: todos los largos de la caché KV (ver patches.py, punto 3)."""
        steps = (self.dec.cfg.temporal_max_past + 24) if full else 3 * self.chunk
        log(f"  calentando {steps} cuadros ...")
        for i in range(-(-steps // self.chunk)):         # con el chunk real: el decodificador compila para esa forma
            self.step(dict(DEFAULT_CONTROLS, temperature=1.1 + 0.01 * (i % 2), top_k=50 - i % 2), set(), None)
        self.reset(0)

    # ---- estado ----------------------------------------------------------
    def reset(self, seed=0):
        torch = self._torch
        self.gen = torch.Generator(device=self.dev).manual_seed(int(seed))
        self.dstate = self.dec.init_streaming_f(1, self.dev, self.dt)
        self.decode_state = self.mrt.init_decode_state()
        self.source = None
        self.sig = None
        self.prev_active = set()
        self.had_onsets = False

    def step(self, c, active, tokens):
        """Genera `chunk` cuadros con el condicionamiento dado. Devuelve float32 [N,2]."""
        sys, mrt = self._sys, self.mrt
        active = set(active)
        unmask, onsetmode, drumless = int(c["unmask"]), bool(c["onsetmode"]), bool(c["drumless"])
        tokens = list(tokens) if tokens is not None else []
        tokens = (tokens + [-1] * mrt.num_musiccoca)[:mrt.num_musiccoca]
        toks = []
        torch = self._torch
        t0 = time.perf_counter()
        for _ in range(self.chunk):
            sig = (tuple(sorted(active)), unmask, onsetmode, drumless, round(float(c["cfg_style"]), 3),
                   round(float(c["cfg_notes"]), 3), round(float(c["cfg_drums"]), 3), tuple(tokens))
            if self.source is None or sig != self.sig or self.had_onsets:
                onsets = active - self.prev_active
                self.prev_active = set(active)
                self.had_onsets = onsetmode and bool(onsets)   # el ataque pasa a sostenido en el cuadro siguiente
                self.sig = sig
                nvec = build_note_vector(active, onsets, unmask, onsetmode)
                drm = [0] if drumless else [-1]
                # solo (>=127) sin notas: cfg_notes al máximo para silenciar la melodía (como JamApp nativo)
                cfg_notes = 7.0 if (unmask >= 127 and not active) else c["cfg_notes"]
                cfgs = [sys.discretize_cfg(c["cfg_style"], 0.2, 40), sys.discretize_cfg(cfg_notes, 0.2, 40),
                        sys.discretize_cfg(c["cfg_drums"], 1.0, 8)]
                cond = mrt._conditioning(tokens, nvec, drm, cfgs)
                self.source = mrt.model.encode(cond).to(self.dt)
            if self.frame_fn is not None:
                tk = (float(c["temperature"]), int(c["top_k"]))
                if self._tk is None or self._tk[0] != tk:
                    self._tk = (tk, torch.tensor(tk[0], device=self.dev, dtype=torch.float32),
                                torch.tensor(tk[1], device=self.dev, dtype=torch.long))
                st, V = self.dstate, self.dec.cfg.vocab_size
                noise = torch.stack([torch.rand((1, 1, V), generator=self.gen, device=self.dev)
                                     for _ in range(self.dec.cfg.num_codebooks)])
                frame, st["self"], st["cross"] = self.frame_fn(
                    st["prev"], st["self"], st["cross"], self.source, noise, self._tk[1], self._tk[2])
                st["prev"] = frame
                toks.append(frame)
            else:
                sampler = sys.make_sampler(c["temperature"], c["top_k"], self.gen)
                toks.append(self.dec.step_f(self.dstate, self.source, sampler=sampler,
                                            temporal_step=mrt._temporal_step, depth_step=mrt._depth_step))
        codes = toks[0] if len(toks) == 1 else torch.cat(toks, dim=1)
        if self._cuda:
            torch.cuda.synchronize()                    # para separar el tiempo del modelo del decodificador
        t1 = time.perf_counter()
        audio = (self.decode_fn or mrt.decode_stream)(codes, self.decode_state)
        out = audio[0].float().cpu().numpy()
        t2 = time.perf_counter()
        self.gen_ms, self.dec_ms = (t1 - t0) * 1000 / self.chunk, (t2 - t1) * 1000 / self.chunk
        return np.clip(out * OUTPUT_GAIN, -1.0, 1.0).astype(np.float32, copy=False)

    def vram(self):
        torch = self._torch
        try:
            free, total = torch.cuda.mem_get_info()
            return {"used_mb": (total - free) / 2**20, "total_mb": total / 2**20,
                    "torch_mb": torch.cuda.memory_allocated() / 2**20,
                    "peak_mb": torch.cuda.max_memory_allocated() / 2**20}
        except Exception:
            return None

    def info(self):
        name = ""
        try:
            name = self._torch.cuda.get_device_name(0)
        except Exception:
            pass
        return {"model": f"mrt2_{self.model}", "mode": self.mode, "demo": False, "chunk": self.chunk,
                "decoder": "compiled" if self.decode_fn is not None else "eager",
                "gpu": name, "warning": self.warning, "torch": self._torch.__version__}


class DemoEngine:
    """Sintetizador simple SIN el modelo: sirve para probar audio, MIDI e interfaz.

    No es Magenta RealTime: toca las notas que recibe y un acorde suave de fondo.
    """
    demo = True
    style_model = None

    def __init__(self, chunk=1, compute_ms=20.0):
        self.chunk, self.compute_ms = max(1, int(chunk)), compute_ms
        self.model, self.mode, self.warning = "demo", "demo", "MODO DEMO: sintetizador de prueba, no es el modelo."
        self.reset(0)

    def reset(self, seed=0):
        self.phase = {}       # tono -> fase
        self.level = {}       # tono -> nivel actual
        self.t = 0

    def step(self, c, active, tokens):
        n = config.FRAME * self.chunk
        t0 = time.perf_counter()
        active = set(active)
        if not c["drumless"] and not active:
            active = {48, 55, 64}                       # fondo para oír que "suena sin parar"
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        out = np.zeros(n, dtype=np.float32)
        for p in set(self.level) | active:
            a0 = self.level.get(p, 0.0)
            a1 = 0.16 if p in active else 0.0
            ph = self.phase.get(p, 0.0)
            f = 440.0 * 2 ** ((p - 69) / 12)
            x = ph + 2 * math.pi * f / config.SR * np.arange(n, dtype=np.float64)
            out += (np.sin(x) + 0.3 * np.sin(2 * x)).astype(np.float32) * (a0 + (a1 - a0) * ramp)
            self.phase[p] = float((ph + 2 * math.pi * f / config.SR * n) % (2 * math.pi))
            if a1 == 0.0:
                self.level.pop(p, None); self.phase.pop(p, None)
            else:
                self.level[p] = a1
        rest = self.compute_ms * self.chunk / 1000.0 - (time.perf_counter() - t0)
        if rest > 0:
            time.sleep(rest)                            # simula el costo de inferencia
        return np.clip(np.stack([out, out], axis=1), -1.0, 1.0)

    def vram(self):
        return None

    def info(self):
        return {"model": "demo", "mode": "demo", "demo": True, "chunk": self.chunk, "gpu": "",
                "warning": self.warning, "torch": ""}
