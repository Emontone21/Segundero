"""Detecta la GPU (nvidia-smi) y dice qué modelo es viable.  Uso: python -m jamapp.sysinfo"""
import subprocess


def gpu_info():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        name, total, used, driver = [x.strip() for x in out.strip().splitlines()[0].split(",")]
        return {"name": name, "vram_mb": int(total), "used_mb": int(used), "driver": driver}
    except Exception:
        return None


def advice(g):
    if g is None:
        return ["No encontré nvidia-smi: hace falta una GPU NVIDIA con su driver instalado."]
    gb = g["vram_mb"] / 1024
    lines = [f"GPU: {g['name']} | VRAM: {gb:.1f} GB ({g['used_mb']} MB en uso) | driver {g['driver']}"]
    if gb < 4:
        lines.append("VRAM insuficiente: mrt2_small necesita alrededor de 2-3 GB libres.")
    elif gb < 11.5:
        lines.append("Modelo posible: mrt2_small. mrt2_base (9,2 GB de pesos) no entra.")
    else:
        lines.append("Modelo recomendado: mrt2_small. mrt2_base entra solo (nunca junto con small) "
                     "y es mucho más pesado: medilo con el benchmark antes de usarlo en vivo.")
    lines.append("Referencia medida por terceros: RTX 4070 12 GB = ~24 ms por cuadro con mrt2_small "
                 "compilado (el límite es 40 ms). Una GPU más lenta puede no llegar: el benchmark lo dice.")
    return lines


if __name__ == "__main__":
    print("\n".join(advice(gpu_info())))
