"""Descarga los pesos de Magenta RealTime 2 y MusicCoCa.

El token se lee SOLO de la variable de entorno HF_TOKEN (no se acepta por argumento
ni se guarda en ningún archivo). Necesita acceso a google/magenta-realtime-2.

Uso:  python -m jamapp.download_weights [small|base|both]
"""
import os
import sys

from . import config


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "small"
    if which not in ("small", "base", "both"):
        sys.exit(__doc__)
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Falta la variable de entorno HF_TOKEN.\n"
                 "  1. Aceptá los términos en https://huggingface.co/google/magenta-realtime-2\n"
                 "  2. Creá un token de lectura en https://huggingface.co/settings/tokens\n"
                 "  3. En una terminal:  setx HF_TOKEN <tu_token>   (y abrí una terminal nueva)")
    from huggingface_hub import hf_hub_download
    config.MODEL_HOME.mkdir(parents=True, exist_ok=True)
    for m in (["small", "base"] if which == "both" else [which]):
        print(f"Descargando mrt2_{m} ...", flush=True)
        p = hf_hub_download(config.WEIGHTS_REPO, f"checkpoints/{config.CHECKPOINTS[m]}",
                            local_dir=str(config.MODEL_HOME), token=token)
        print(f"  listo: {p} ({os.path.getsize(p) / 2**30:.2f} GB)")
    print("Descargando MusicCoCa (estilos de texto y audio) ...", flush=True)
    for f in ("text_encoder.pt", "quantizer.pt", "spm.model", "music_encoder.pt", "mel_params.npz"):
        hf_hub_download(config.MUSICCOCA_REPO, f, token=token)
    print("Pesos completos.")


if __name__ == "__main__":
    main()
