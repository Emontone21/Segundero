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

4. make_frame_fn() / compile_frame()
   Con (2), cada cuadro son 13 llamadas a grafos compilados (1 temporal + 12 de
   profundidad) con el muestreo en PyTorch suelto en el medio: decenas de operaciones
   chicas por cuadro, que en Windows cuestan varios ms. make_frame_fn arma el cuadro
   ENTERO (paso temporal + los 12 codebooks + muestreo) como una sola función, usando
   solo métodos públicos del decoder, para compilarla como un único grafo. Es una
   reescritura de `MultivariateDecoder.step_f` + `make_sampler` del port (Google LLC,
   Apache-2.0) y produce exactamente los mismos tokens con el mismo ruido (hay una
   prueba que lo verifica). La temperatura y el top-k entran como tensores para que
   mover esos controles no dispare recompilaciones.

5. make_decode_fn() / compile_decoder()
   El decodificador de audio (SpectroStream en streaming) son ~45 convoluciones chicas
   que en eager cuestan ~11 ms por cuadro en una RTX 4050. Se compila con torch.compile
   la misma función del port (`decode_streaming`, más la búsqueda de embeddings), sin
   reescribirla. Como no se pudo probar sin los pesos, al cargar SE VERIFICA en la GPU
   del usuario: se decodifican los mismos cuadros con la versión original y con la
   compilada y se comparan las muestras. Si difiere o falla, se usa la original y se avisa.

6. boost_priority()
   Sube la prioridad del proceso en Windows para reducir los picos de tiempo por cuadro.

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


def make_frame_fn(dec):
    """Devuelve frame(prev, self_kv, cross_kv, source, noise, temperature, top_k)
    -> (frame [b,1,Q], self_kv, cross_kv). Equivale a dec.step_f con make_sampler.

    noise: [Q, b, 1, vocab] uniforme(0,1); temperature: tensor escalar float;
    top_k: tensor escalar long (1..codebook_size)."""
    cfg = dec.cfg
    keep = cfg.temporal_max_past + 1
    dd = cfg.depth
    Q, cb, res = cfg.num_codebooks, cfg.codebook_size, cfg.num_reserved_tokens

    def frame(prev, self_kv, cross_kv, source, noise, temperature, top_k):
        to, new_self, new_cross = dec.temporal_step_fn(prev, self_kv, cross_kv, source)
        new_self = [(k[:, -keep:], v[:, -keep:]) for k, v in new_self]
        new_cross = [(k[:, -keep:], v[:, -keep:]) for k, v in new_cross]
        z = torch.zeros(to.shape[0], 0, dd.num_heads, dd.dim_per_head, device=to.device, dtype=to.dtype)
        depth_kv = [(z, z) for _ in range(dd.num_layers)]
        depth_input = to
        kidx = (top_k - 1).clamp(0, cb - 1).reshape(1, 1, 1)
        samples = []
        for q in range(Q):
            logits, depth_kv = dec.depth_step_fn(depth_input, depth_kv)
            lo = res + q * cb
            lg = logits.float()[..., lo:lo + cb]                    # solo el rango válido de este codebook
            kth = torch.sort(lg, dim=-1, descending=True).values.gather(-1, kidx.expand(lg.shape[0], 1, 1))
            lg = torch.where(lg >= kth, lg, torch.full_like(lg, -1e9))
            u = noise[q][..., lo:lo + cb].clamp(1e-10, 1 - 1e-7)
            lg = lg + (-torch.log(-torch.log(u))) * temperature
            tok = lg.argmax(dim=-1) + lo
            samples.append(tok)
            depth_input = dec.embed(tok)
        return torch.stack(samples, dim=-1), new_self, new_cross
    return frame


def compile_frame(mrt):
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 64
    return torch.compile(make_frame_fn(mrt.model.decoder), dynamic=True)


def make_decode_fn(mrt):
    """decode(codes [b,t,Q], state) -> audio [b,N,2]. Igual que MagentaRT2.decode_stream."""
    from magenta_rt.torch.spectrostream import codes_to_embeddings
    from magenta_rt.torch.system import convert_from_unique_codes
    dec, quant, cb, dt = mrt.dec, mrt.quant, mrt.codebook_size, mrt.dtype

    def decode(codes, state):
        emb = codes_to_embeddings(convert_from_unique_codes(codes, cb), quant)
        return dec.decode_streaming(emb.to(dt), state)
    return decode


def compile_decoder(mrt, chunk=1, frames=10):
    """Compila el decodificador y lo compara contra el original en esta GPU.
    Devuelve la función compilada, o lanza una excepción si falla o no coincide."""
    disable_grad()
    fn = torch.compile(make_decode_fn(mrt))
    cfg = mrt.model.decoder.cfg
    g = torch.Generator().manual_seed(0)
    ref_state, new_state = mrt.init_decode_state(), mrt.init_decode_state()
    worst = 0.0
    for _ in range(frames):
        codes = torch.randint(0, cfg.codebook_size, (1, chunk, cfg.num_codebooks), generator=g)
        codes = (codes + cfg.num_reserved_tokens
                 + torch.arange(cfg.num_codebooks) * cfg.codebook_size).to(mrt.device)
        a = mrt.decode_stream(codes, ref_state).float()
        b = fn(codes, new_state).float()
        if a.shape != b.shape:
            raise RuntimeError(f"el decodificador compilado devuelve otra forma: {tuple(b.shape)} vs {tuple(a.shape)}")
        if a.numel():
            err = float((a - b).abs().max()) / (float(a.abs().max()) + 1e-3)
            worst = max(worst, err)
    if not worst < 0.05:
        raise RuntimeError(f"el decodificador compilado no coincide con el original (diferencia relativa {worst:.3f})")
    return fn, worst


def boost_priority() -> None:
    import sys
    if sys.platform != "win32":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00000080)      # HIGH_PRIORITY_CLASS
    except Exception:
        pass


def tune_backend() -> None:
    """Deja que cuDNN elija el algoritmo de convolución más rápido para el decodificador
    de audio (las formas son fijas en streaming)."""
    torch.backends.cudnn.benchmark = True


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
