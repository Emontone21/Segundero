"""Parches en tiempo de ejecución sobre el port PyTorch de Magenta RealTime 2.

El código del Space (vendor/magenta-rt-jam) NO se modifica. Todo lo que hubo que
corregir o acelerar para Windows + GPU de consumo vive en este archivo:

1. disable_grad()
   En el Space, `decode_stream` / `generate` llevan @torch.no_grad, pero
   `decoder.step_f` y `model.encode` no. Como el streaming los llama directamente,
   autograd arma un grafo por cuadro y la VRAM crece (~17 MB/cuadro) hasta quedarse
   sin memoria. El modo grad es *por hilo*: hay que llamarlo en cada hilo que toque
   el modelo (principal, generación, estilos).

2. compile_steps()
   El camino rápido oficial (AOTInductor) no existe en Windows y sus artefactos son
   para otra arquitectura de GPU. En su lugar se compilan las dos funciones por
   cuadro con torch.compile(dynamic=True) y se conectan con `apply_compiled`, que es
   la API pública del propio port para inyectar pasos compilados.

3. warm_up()
   torch.compile(dynamic=True) se re-especializa para cada largo de la caché KV
   mientras crece (0..temporal_max_past). Sin recorrer todos los largos antes de
   tocar, aparecen pausas de segundos en pleno stream. Se hace una vez al arrancar.

Hallazgos y receta: babakarto/magenta-rt-local-windows (Apache-2.0), verificados en
RTX 4070 + torch 2.6.0+cu124. El uso de torch 2.6 es deliberado (2.8 se queda sin
memoria en eager y su torch.compile pide MSVC).
"""
import torch

DEFAULT_CFGS = (1.6, 2.4, 4.0)   # estilo, notas, batería (valores por defecto de Jam)


def disable_grad() -> None:
    torch.set_grad_enabled(False)


def compile_steps(mrt) -> None:
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 64     # margen para las especializaciones por largo KV
    dec = mrt.model.decoder
    mrt.apply_compiled(
        temporal_step=torch.compile(dec.temporal_step_fn, dynamic=True),
        depth_step=torch.compile(dec.depth_step_fn, dynamic=True))


def uncompile_steps(mrt) -> None:
    mrt._temporal_step = None
    mrt._depth_step = None


def warm_up(mrt, full: bool = True, log=print) -> None:
    """Recorre el paso por cuadro (y el decodificador) antes de servir audio."""
    from magenta_rt.torch.system import make_sampler, discretize_cfg
    disable_grad()
    dec, dev, dt = mrt.model.decoder, mrt.device, mrt.dtype
    gen = torch.Generator(device=dev).manual_seed(0)
    state = dec.init_streaming_f(1, dev, dt)
    cfgs = [discretize_cfg(DEFAULT_CFGS[0], 0.2, 40), discretize_cfg(DEFAULT_CFGS[1], 0.2, 40),
            discretize_cfg(DEFAULT_CFGS[2], 1.0, 8)]
    cond = mrt._conditioning([-1] * mrt.num_musiccoca, [-1] * 128, [-1], cfgs)
    source = mrt.model.encode(cond).to(dt)
    steps = (dec.cfg.temporal_max_past + 24) if full else 3
    log(f"  calentando {steps} cuadros ...")
    dstate = mrt.init_decode_state()
    for _ in range(steps):
        tok = dec.step_f(state, source, sampler=make_sampler(1.1, 50, gen),
                         temporal_step=mrt._temporal_step, depth_step=mrt._depth_step)
        mrt.decode_stream(tok, dstate)
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()
