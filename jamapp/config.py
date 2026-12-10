"""Rutas y constantes de la app."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR_DIR = ROOT / "vendor" / "magenta-rt-jam"          # clon del Space oficial (sin tocar)
SPACE_URL = "https://huggingface.co/spaces/magenta-community/magenta-rt-jam"
SPACE_COMMIT = "dfd4eb65e8ebf7eaa9be263d9937ddbee1666262"  # commit contra el que se escribió la app
WEIGHTS_REPO = "google/magenta-realtime-2"
MUSICCOCA_REPO = "magenta-torch/magenta-rt-musiccoca-torch"

MAGENTA_HOME = Path(os.environ.get("MAGENTA_HOME") or (ROOT / "magenta-home"))
MODEL_HOME = MAGENTA_HOME / "magenta-rt-v2"              # -> checkpoints/<modelo>.safetensors
RECORDINGS_DIR = ROOT / "recordings"
BENCH_DIR = ROOT / "benchmarks"
WEB_DIR = Path(__file__).resolve().parent / "web"

SR = 48000
FRAME = 1920            # muestras por cuadro (40 ms)
FRAME_MS = 40.0

CHECKPOINTS = {"small": "mrt2_small.safetensors", "base": "mrt2_base.safetensors"}


def checkpoint_path(model: str) -> Path:
    return MODEL_HOME / "checkpoints" / CHECKPOINTS[model]


def add_vendor_to_path() -> None:
    """Deja importable el paquete `magenta_rt` del Space sin copiarlo ni modificarlo."""
    if not (VENDOR_DIR / "magenta_rt" / "torch" / "system.py").is_file():
        raise RuntimeError(
            f"No encuentro el código del Space en {VENDOR_DIR}.\n"
            "Ejecutá install.bat (o cloná el Space ahí con GIT_LFS_SKIP_SMUDGE=1).")
    p = str(VENDOR_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
