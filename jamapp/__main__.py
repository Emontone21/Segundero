"""Arranque de la app.  Uso: python -m jamapp [--model small|base] [--demo] [--eager] [--port 7860]"""
import argparse
import sys
import threading
import webbrowser

from . import sysinfo


def main():
    ap = argparse.ArgumentParser(description="MRT2 Jam para Windows")
    ap.add_argument("--model", choices=["small", "base"], default="small")
    ap.add_argument("--demo", action="store_true", help="sin modelo: sintetizador de prueba")
    ap.add_argument("--eager", action="store_true", help="sin torch.compile (no llega a tiempo real)")
    ap.add_argument("--compile", choices=["frame", "steps", "off"], default="frame",
                    help="frame = cuadro entero (más rápido); steps = por pasos; off = eager")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--chunk", type=int, default=1, help="cuadros por paso (1 = menor latencia)")
    ap.add_argument("--style-device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--sim-drummer", type=float, metavar="BPM", default=None,
                    help="batería de prueba a ese tempo, para probar el acompañamiento sin batería")
    a = ap.parse_args()

    if a.demo:
        from .engine import DemoEngine
        engine = DemoEngine(chunk=a.chunk)
        print("MODO DEMO: no se carga el modelo.")
    else:
        from .engine import EngineError, RealEngine
        from . import patches
        patches.boost_priority()
        print("\n".join(sysinfo.advice(sysinfo.gpu_info())))
        try:
            engine = RealEngine.load(a.model, compile="off" if a.eager else a.compile, dtype=a.dtype,
                                     style_device=a.style_device, chunk=a.chunk)
        except (EngineError, RuntimeError) as e:
            sys.exit(f"\nNo pude cargar el motor:\n{e}")

    import uvicorn
    from .server import create_app
    from .session import JamSession
    session = JamSession(engine)
    if a.sim_drummer:
        session.live.open_simulated(a.sim_drummer)
    url = f"http://127.0.0.1:{a.port}"
    print(f"\nListo. Abrí {url}  (Ctrl+C para salir)")
    if not a.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    try:
        uvicorn.run(create_app(session), host="127.0.0.1", port=a.port, log_level="warning")
    finally:
        session.close()


if __name__ == "__main__":
    main()
