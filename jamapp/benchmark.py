"""Benchmark sin interfaz: genera N segundos a ritmo de tiempo real y mide.

Mide ms por cuadro (promedio, p50, p95, p99, máx), VRAM y cortes. La reproducción se
simula con un reloj (sin placa de audio) usando el mismo buffer circular y el mismo
hilo de generación que la app, y se cambian notas cada 0,5 s para incluir el costo de
re-codificar el condicionamiento, como al tocar.

Uso:  python -m jamapp.benchmark [--model small|base] [--seconds 60] [--eager]
                                 [--dtype bf16|fp16|fp32] [--chunk 1] [--buffer-ms 80] [--wav]
"""
import argparse
import json
import random
import time

import numpy as np

from . import audio, config, sysinfo
from .session import JamSession


def main():
    ap = argparse.ArgumentParser(description="Benchmark de Magenta RealTime 2 en esta máquina")
    ap.add_argument("--model", choices=["small", "base"], default="small")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--eager", action="store_true", help="sin torch.compile")
    ap.add_argument("--compile", choices=["frame", "steps", "off"], default="frame",
                    help="frame = cuadro entero (más rápido); steps = por pasos; off = eager")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--chunk", type=int, default=1, help="cuadros por paso de decodificación")
    ap.add_argument("--buffer-ms", type=int, default=80)
    ap.add_argument("--wav", action="store_true", help="guardar el audio generado")
    ap.add_argument("--demo", action="store_true", help="motor de prueba, sin modelo")
    a = ap.parse_args()

    from . import patches
    patches.boost_priority()
    g = sysinfo.gpu_info()
    print("\n".join(sysinfo.advice(g)), flush=True)
    if a.demo:
        from .engine import DemoEngine
        eng = DemoEngine(chunk=a.chunk)
    else:
        from .engine import RealEngine
        t = time.time()
        eng = RealEngine.load(a.model, compile="off" if a.eager else a.compile, dtype=a.dtype, chunk=a.chunk)
        print(f"Motor listo en {time.time() - t:.0f} s, modo {eng.mode}.", flush=True)

    ses = JamSession(eng, output_factory=audio.NullOutput)
    ses.set_controls(buffer_ms=a.buffer_ms)
    ses.styles.set_slots([{"id": "0", "text": "warm jazz piano trio", "weight": 1.0}])
    time.sleep(1.0)
    times, vram, parts = [], [], []
    if a.wav:
        ses.recorder.start()
    ses.play()
    orig_add = ses.stats.add

    def add(ms, n=1):                      # guardar todos los cuadros, no solo la ventana
        times.extend([ms] * n)
        parts.append((getattr(eng, "gen_ms", 0.0), getattr(eng, "dec_ms", 0.0)))
        orig_add(ms, n)
    ses.stats.add = add
    rng = random.Random(0)
    t0 = time.time()
    held = []
    print(f"Generando {a.seconds:.0f} s ...", flush=True)
    while time.time() - t0 < a.seconds:
        time.sleep(0.5)
        for p in held:
            ses.notes.off(p, "bench")
        held = [rng.randint(48, 84) for _ in range(rng.randint(0, 3))]
        for p in held:
            ses.notes.on(p, "bench")
        v = eng.vram()
        if v:
            vram.append(v["used_mb"])
        if ses.error:
            break
    m = ses.meters()
    ses.stop()
    rec = ses.recorder.last if a.wav else None
    ses.close()

    t = np.array(times[10:] or times or [0.0])       # descarta los primeros cuadros
    v = eng.vram() or {}
    pa = np.array(parts[10:] or [(0.0, 0.0)])
    res = {
        "ms_model_avg": float(pa[:, 0].mean()), "ms_decoder_avg": float(pa[:, 1].mean()),
        "gpu": g, "engine": eng.info(), "dtype": a.dtype, "seconds": a.seconds, "buffer_ms": a.buffer_ms,
        "frames": int(len(t)), "ms_avg": float(t.mean()), "ms_p50": float(np.percentile(t, 50)),
        "ms_p95": float(np.percentile(t, 95)), "ms_p99": float(np.percentile(t, 99)), "ms_max": float(t.max()),
        "late_frames": int((t > config.FRAME_MS).sum()), "underruns": m["underruns"],
        "audio_seconds": len(times) * config.FRAME_MS / 1000.0,
        "vram_first_mb": vram[0] if vram else None, "vram_last_mb": vram[-1] if vram else None,
        "vram_torch_peak_mb": v.get("peak_mb"), "vram_total_mb": v.get("total_mb"),
        "error": ses.error, "wav": rec,
    }
    config.BENCH_DIR.mkdir(exist_ok=True)
    path = config.BENCH_DIR / f"bench-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    ok = res["ms_p95"] <= config.FRAME_MS and res["underruns"] == 0 and not res["error"]
    print("\n===== RESULTADO =====")
    print(f"modelo {res['engine']['model']} | modo {res['engine']['mode']} | decodificador "
          f"{res['engine'].get('decoder', '-')} | {a.dtype} | chunk {a.chunk}")
    print(f"ms por cuadro : promedio {res['ms_avg']:.1f} | p50 {res['ms_p50']:.1f} | p95 {res['ms_p95']:.1f} "
          f"| p99 {res['ms_p99']:.1f} | máx {res['ms_max']:.1f}   (límite {config.FRAME_MS:.0f})")
    print(f"desglose      : modelo {res['ms_model_avg']:.1f} ms + decodificador de audio {res['ms_decoder_avg']:.1f} ms")
    print(f"cuadros       : {res['frames']} ({res['late_frames']} por encima de 40 ms)")
    print(f"audio generado: {res['audio_seconds']:.1f} s en {a.seconds:.0f} s de reloj")
    print(f"cortes        : {res['underruns']} (con colchón de {a.buffer_ms} ms)")
    if vram:
        print(f"VRAM (GPU)    : inicio {vram[0]:.0f} MB -> fin {vram[-1]:.0f} MB "
              f"| pico torch {res['vram_torch_peak_mb']:.0f} MB | total {res['vram_total_mb']:.0f} MB")
        if vram[-1] - vram[0] > 300:
            print("  ATENCIÓN: la VRAM creció durante la prueba (posible fuga).")
    if res["error"]:
        print("ERROR:", res["error"])
    print("VEREDICTO     :", "TIEMPO REAL OK" if ok else "NO llega a tiempo real estable")
    if not ok and not a.demo:
        print("Probá, en este orden: 1) notebook enchufada, modo de máximo rendimiento y sin otros programas "
              "usando la GPU; 2) --chunk 2 o 3 (menos llamadas al decodificador, +40/80 ms de latencia); "
              "3) --buffer-ms 150 si el promedio está por debajo de 40 pero hay picos; 4) --dtype fp16. "
              "Si el PROMEDIO supera 40 ms, ningún colchón alcanza: la GPU no llega.")
    print(f"Detalle guardado en {path}")


if __name__ == "__main__":
    main()
