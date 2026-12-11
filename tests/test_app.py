"""Pruebas sin GPU: usan el motor demo y, si está el Space clonado, el Depthformer real
con pesos al azar en CPU para validar las llamadas al port."""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from jamapp import audio, config
from jamapp.engine import DEFAULT_CONTROLS, DemoEngine, build_note_vector
from jamapp.inputs import NoteState, StyleMixer
from jamapp.session import JamSession


def test_note_vector():
    v = build_note_vector({60}, set(), 0, False)
    assert v[60] == 3 and v[61] == -1
    v = build_note_vector({60}, {60}, 2, True)
    assert v[60] == 2 and v[58] == 0 and v[62] == 0 and v[63] == -1
    assert build_note_vector({60}, set(), 0, True)[60] == 1
    assert set(build_note_vector(set(), set(), 127, False)) == {0}


def test_short_note_is_latched():
    n = NoteState()
    n.on(60); n.off(60)
    assert n.take() == {60} and n.take() == set()
    n.on(62, "midi"); n.set_pedal(True); n.off(62, "midi")
    assert n.take() == {62}
    n.set_pedal(False)
    assert n.take() == set()


def test_ring_buffer_underrun_and_latency():
    r = audio.RingBuffer(1.0)
    assert not r.read(480, 960).any() and r.underruns == 0          # juntando colchón: no es corte
    r.write(np.ones((1920, 2), np.float32), [(1920, time.perf_counter())])
    assert r.read(480, 960).all()
    r.read(1440, 960)
    assert r.latency_ms is not None and r.latency_ms < 100
    r.read(480, 960)
    assert r.underruns == 1
    big = np.arange(48000 * 2, dtype=np.float32).reshape(-1, 2)     # da la vuelta al buffer
    r.write(big[:30000]); r.read(30000, 0); r.write(big[30000:])
    assert np.array_equal(r.read(18000, 0), big[30000:])


def test_session_demo_runs_without_dropouts(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RECORDINGS_DIR", tmp_path)
    s = JamSession(DemoEngine(), output_factory=audio.NullOutput)
    s.play(); time.sleep(0.5)
    s.recorder.start(); s.notes.on(60); time.sleep(1.5)
    m = s.meters()
    s.stop()
    assert m["underruns"] <= 1 and m["frames"] > 30      # tolera un tropiezo del reloj de la máquina de pruebas
    assert 15 < m["frame"]["avg"] < 40
    assert 40 < m["latency_ms"] < 200, m["latency_ms"]
    assert m["buffer_ms"] <= DEFAULT_CONTROLS["buffer_ms"] + 45
    import soundfile as sf
    x, sr = sf.read(str(tmp_path / s.recorder.last["file"]))
    assert sr == 48000 and x.shape[1] == 2 and len(x) > 48000 and np.abs(x).max() > 0.05
    s.close()


def test_slow_engine_reports_dropouts():
    s = JamSession(DemoEngine(compute_ms=60), output_factory=audio.NullOutput)
    s.play(); time.sleep(1.5)
    m = s.meters(); s.close()
    assert m["underruns"] > 0 and m["frame"]["p95"] > 40 and m["late"] > 0


def test_style_mixer_blends_and_caches():
    import torch

    class FakeSM:
        calls = 0
        def embed(self, t):
            FakeSM.calls += 1
            return torch.full((4,), float(len(t)))
        def tokenize(self, e):
            return np.array([int(round(float(e[0])))])
    m = StyleMixer(FakeSM())
    m.set_slots([{"id": "a", "text": "ab", "weight": 1}, {"id": "b", "text": "abcdef", "weight": 1},
                 {"id": "c", "text": "zzzzzzzz", "weight": 0}])
    time.sleep(0.3)
    assert m.tokens == [4] and FakeSM.calls == 2
    m.set_slots([{"id": "a", "text": "ab", "weight": 1}, {"id": "b", "text": "abcdef", "weight": 0}])
    time.sleep(0.3)
    assert m.tokens == [2] and FakeSM.calls == 2
    m.set_slots([]); time.sleep(0.3)
    assert m.tokens is None
    m.close()


def test_server_api_and_ws(tmp_path, monkeypatch):
    from jamapp.server import create_app
    monkeypatch.setattr(config, "RECORDINGS_DIR", tmp_path)
    s = JamSession(DemoEngine(), output_factory=audio.NullOutput)
    c = TestClient(create_app(s))
    assert "MRT2" in c.get("/").text
    st = c.get("/api/state").json()
    assert st["engine"]["demo"] and st["controls"]["temperature"] == 1.1
    with c.websocket_connect("/ws") as ws:
        ws.send_json({"type": "set", "values": {"temperature": 9, "drumless": True, "bogus": 1}})
        ws.send_json({"type": "play"})
        ws.send_json({"type": "note", "on": True, "pitch": 64})
        ws.send_json({"type": "record", "on": True})
        time.sleep(1.0)
        m = None
        for _ in range(40):
            m = ws.receive_json()
            if m["playing"] and m["recording"]["active"] and m["frames"] > 5:
                break
        assert m["playing"] and 64 in m["notes"] and m["recording"]["active"]
        assert s.controls["temperature"] == 2.0 and s.controls["drumless"] is True
        ws.send_json({"type": "stop"})
        for _ in range(40):
            m = ws.receive_json()
            if not m["playing"]:
                break
        assert not m["playing"] and m["recording"]["last"]["seconds"] > 0.3
    assert c.get("/recordings/" + m["recording"]["last"]["file"]).status_code == 200
    assert c.get("/recordings/..%2Fx.wav").status_code == 404
    assert c.post("/api/style-audio/0", content=b"nope").status_code == 400
    s.close()


@pytest.mark.skipif(not (config.VENDOR_DIR / "magenta_rt").is_dir(), reason="Space no clonado")
def test_real_engine_against_vendor_port_cpu():
    """Depthformer real (pesos al azar, CPU, fp32) + decodificador simulado."""
    config.add_vendor_to_path()
    import torch
    from magenta_rt.torch.depthformer import Depthformer, config_for
    from magenta_rt.torch.system import MagentaRT2
    from jamapp import patches
    from jamapp.engine import RealEngine
    patches.disable_grad()
    cfg = config_for("mrt2_small")
    mrt = MagentaRT2.__new__(MagentaRT2)
    mrt.cfg, mrt.device, mrt.dtype = cfg, "cpu", torch.float32
    mrt.model = Depthformer(cfg).eval()
    mrt._temporal_step = mrt._depth_step = None
    mrt._style_model = None
    mrt.num_musiccoca, mrt.codebook_size = cfg.musiccoca_rvq, cfg.codebook_size
    seen = []
    mrt.init_decode_state = lambda: {}
    def decode_stream(codes, state):
        seen.append(codes)
        return torch.zeros(1, codes.shape[1] * 1920, 2)
    mrt.decode_stream = decode_stream
    eng = RealEngine(mrt, mode="eager")
    c = dict(DEFAULT_CONTROLS, onsetmode=True)
    out = eng.step(c, {60, 64}, [5] * 12)
    assert out.shape == (1920, 2) and out.dtype == np.float32
    assert seen[0].shape == (1, 1, 12) and not seen[0].requires_grad
    src = eng.source
    assert eng.had_onsets
    eng.step(c, {60, 64}, [5] * 12)                  # el ataque pasa a sostenido: re-encode
    assert eng.source is not src and not eng.had_onsets
    src = eng.source
    eng.step(c, {60, 64}, [5] * 12)                  # sin cambios: no re-encode
    assert eng.source is src and not eng.source.requires_grad
    eng.step(c, set(), None)                         # estilo enmascarado
    assert eng.dstate["self"][0][0].shape[1] == 4
    patches.warm_up(mrt, full=False, log=lambda *_: None)

    # El cuadro entero en una función (patches.make_frame_fn) da los mismos tokens que step_f.
    def run(frame_fn, n=4, **ctl):
        del seen[:]
        e = RealEngine(mrt, mode="x", frame_fn=frame_fn)
        for i in range(n):
            e.step(dict(DEFAULT_CONTROLS, **ctl), {60} if i else set(), [5] * 12)
        return torch.cat(seen, dim=1)
    fn = patches.make_frame_fn(mrt.model.decoder)
    for ctl in ({}, {"temperature": 0.0}, {"top_k": 1}, {"top_k": 1024, "temperature": 2.0}):
        assert torch.equal(run(None, **ctl), run(fn, **ctl)), ctl
    e = RealEngine(mrt, mode="x", frame_fn=fn)
    e.warm(full=False, log=lambda *_: None)
    assert e.dstate["self"][0][0].shape[1] == 0 and e.gen_ms > 0


@pytest.mark.skipif(not (config.VENDOR_DIR / "magenta_rt").is_dir(), reason="Space no clonado")
def test_frame_fn_compiles_with_torch_compile_cpu():
    """torch.compile del cuadro entero (CPU): mismos tokens que sin compilar, con la
    caché KV creciendo y la temperatura / top-k cambiando en cada cuadro."""
    config.add_vendor_to_path()
    import torch
    from magenta_rt.torch.depthformer import Depthformer, config_for
    from magenta_rt.torch.system import MagentaRT2
    from jamapp import patches
    from jamapp.engine import RealEngine
    patches.disable_grad()
    cfg = config_for("mrt2_small")
    mrt = MagentaRT2.__new__(MagentaRT2)
    mrt.cfg, mrt.device, mrt.dtype = cfg, "cpu", torch.float32
    mrt.model = Depthformer(cfg).eval()
    mrt._temporal_step = mrt._depth_step = None
    mrt._style_model = None
    mrt.num_musiccoca, mrt.codebook_size = cfg.musiccoca_rvq, cfg.codebook_size
    seen = []
    mrt.init_decode_state = lambda: {}
    mrt.decode_stream = lambda codes, state: (seen.append(codes), torch.zeros(1, codes.shape[1] * 1920, 2))[1]

    def run(frame_fn, n=5):
        del seen[:]
        e = RealEngine(mrt, mode="x", frame_fn=frame_fn)
        for i in range(n):
            e.step(dict(DEFAULT_CONTROLS, temperature=1.0 + 0.1 * i, top_k=40 + i), set(), None)
        return torch.cat(seen, dim=1)
    ref = run(patches.make_frame_fn(mrt.model.decoder))
    compiled = patches.compile_frame(mrt)
    assert torch.equal(ref, run(compiled))


def test_live_input_follows_audio_and_ignores_silence():
    import torch
    from jamapp.inputs import LiveInput

    class FakeSM:
        seen = []
        def embed_audio(self, x, sr):
            FakeSM.seen.append((len(x), sr))
            return torch.full((4,), 7.0)
        def tokenize(self, e):
            return np.array([int(round(float(e[0])))])
    m = StyleMixer(FakeSM())
    m.set_slots([{"id": "live", "live": True, "weight": 1}])
    live = LiveInput(m, interval=60)
    live.mode = "estilo"
    live._start(48000)
    live.feed(np.zeros((48000 * 3, 2), np.float32))
    assert live.tick() is False and m.tokens is None          # silencio: no cambia el estilo
    t = np.arange(48000 * 12) / 48000
    live.feed((0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
    assert live.level > 0.25 and len(live.window()) == 480000  # se queda con los últimos 10 s
    assert live.tick() is True and FakeSM.seen[-1] == (480000, 48000)
    time.sleep(0.3)
    assert m.tokens == [7] and live.info()["age"] is not None
    live.close(); time.sleep(0.3)
    assert m.tokens is None
    m.close()


def test_compile_decoder_verifies_against_original_cpu():
    """La compilación del decodificador con estado en un dict (como SpectroStream en
    streaming) coincide con el original, y una versión que difiere se rechaza."""
    import types
    import torch
    import torch.nn.functional as F
    from jamapp import patches
    config.add_vendor_to_path()
    from magenta_rt.torch.depthformer import config_for
    from magenta_rt.torch.system import MagentaRT2
    cfg = config_for("mrt2_small")

    class Dec(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.ParameterDict({"a__k": torch.nn.Parameter(torch.randn(3, 1, 8, 4) * 0.1, requires_grad=False)})
        def decode_streaming(self, emb, st):              # mismo patrón: caché por clave + contador entero
            x = emb.permute(0, 2, 1).unsqueeze(-1)[:, :8]
            c = st.get("ctx")
            if c is None:
                c = x.new_zeros(x.shape[0], x.shape[1], 2, 1)
            xc = torch.cat([c, x], dim=2)
            st["ctx"] = xc[:, :, xc.shape[2] - 2:, :]
            y = F.conv2d(xc, self.w["a__k"].permute(3, 2, 0, 1))
            wm = st.get("_warm", 1)
            if wm > 0:
                d = min(wm, y.shape[2]); y = y[:, :, d:, :]; st["_warm"] = wm - d
            return y.reshape(1, -1, 2)
    mrt = MagentaRT2.__new__(MagentaRT2)
    mrt.cfg, mrt.device, mrt.dtype, mrt.codebook_size = cfg, "cpu", torch.float32, cfg.codebook_size
    mrt.model = types.SimpleNamespace(decoder=types.SimpleNamespace(cfg=cfg))
    mrt.dec, mrt.quant = Dec(), torch.randn(64, 1024, 16)
    fn, err = patches.compile_decoder(mrt, chunk=1, frames=5)
    assert err < 1e-4
    st = {}
    assert fn(torch.full((1, 1, 12), 7), st).shape == (1, 0, 2) and st["_warm"] == 0   # estado nuevo: primer cuadro retenido
    assert fn(torch.full((1, 1, 12), 7), st).shape == (1, 2, 2)
    mrt.decode_stream = lambda codes, state: MagentaRT2.decode_stream(mrt, codes, state) * 2   # "original" distinto
    with pytest.raises(RuntimeError, match="no coincide"):
        patches.compile_decoder(mrt, chunk=1, frames=5)


# ---------------- seguir el ritmo de la batería ----------------
def _track(bpm, seconds=14, pattern=None, jitter=0.0, sr=48000, block=480, accel=0.0):
    from jamapp.rhythm import BeatTracker, synth_drums
    rng = np.random.default_rng(1)
    bt = [0.0]
    while bt[-1] < seconds:
        bt.append(bt[-1] + 60 / (bpm + accel * bt[-1]))
    bt = np.array(bt)
    y = np.concatenate([np.zeros(int(0.7 * sr), np.float32),
                        synth_drums(sr, np.sort(bt + rng.normal(0, jitter, len(bt))), pattern=pattern)])
    tr, T0, lock = BeatTracker(sr), 5000.0, None
    for i in range(0, len(y) - block, block):
        tr.feed(y[i:i + block], T0 + (i + block) / sr)
        if tr.clock and lock is None:
            lock = (i + block) / sr - 0.7
    assert tr.clock is not None, "no enganchó"
    t0, b0, P = tr.clock
    true = T0 + 0.7 + bt[(bt > seconds - 4) & (bt < seconds - 0.3)]
    pos = b0 + (true - t0) / P
    err_ms = np.abs((pos - np.round(pos)) * P * 1000).max()
    first = b0 + (T0 + 0.7 - t0) / P                           # el primer golpe tiene que ser el tiempo 1
    return 60 / P, err_ms, lock, round(first) % 4, tr


@pytest.mark.parametrize("bpm", [76, 92, 104, 120, 133, 150])
def test_beat_tracker_locks_to_tempo_and_phase(bpm):
    est, err_ms, lock, first, tr = _track(bpm)
    assert abs(est / bpm - 1) < 0.01 and err_ms < 12 and lock < 5.0 and first == 0, (est, err_ms, lock, first)
    assert tr.entry % 4 == 0 and tr.entry >= 4


def test_beat_tracker_handles_human_timing_syncopation_and_tempo_drift():
    funk = {"kick": [0, 1.5, 2.5], "snare": [1, 3], "hat": [i / 4 for i in range(16)]}
    est, err_ms, _, first, _ = _track(104, pattern=funk, jitter=0.008)
    assert abs(est / 104 - 1) < 0.015 and err_ms < 20 and first == 0
    est, err_ms, _, _, _ = _track(100, seconds=26, accel=0.5, jitter=0.005)   # acelera de 100 a 113 BPM
    assert 109 < est < 114.5 and err_ms < 30, (est, err_ms)
    est, err_ms, _, _, _ = _track(120, sr=44100, block=441)
    assert abs(est - 120) < 1 and err_ms < 10


def test_beat_tracker_ignores_noise_resets_and_takes_tempo_hints():
    from jamapp.rhythm import BeatTracker
    tr = BeatTracker(48000)
    rng = np.random.default_rng(0)
    for i in range(600):
        tr.feed(rng.normal(0, 0.001, 480).astype(np.float32), 100 + i * 0.01)
    assert tr.onsets == 0 and tr.snapshot(106)["state"] == "esperando" and not tr.stale(106)
    est, _, _, _, tr = _track(120)
    now = tr._env_time
    assert tr.snapshot(now)["state"] == "siguiendo" and not tr.stale(now) and tr.stale(now + 4)
    tr.prefer(0.5)                                              # "es la mitad"
    assert abs(60 / tr.clock[2] - 60) < 1 and tr.entry % 4 == 0
    tr.reset()
    assert tr.clock is None and tr.snapshot(now)["state"] == "esperando"


def test_chords_and_accompaniment_patterns():
    from jamapp.rhythm import Accompanist, bass_pitch, chord_pitches, parse_chords
    assert [c[1] for c in parse_chords("Am F C G")] == [9, 5, 0, 7]
    assert [c[1:] for c in parse_chords("Lam | Fa#m7, Sib - Do7 Emaj7 Bb")] == [
        (9, (0, 3, 7)), (6, (0, 3, 7, 10)), (10, (0, 4, 7)), (0, (0, 4, 7, 10)), (4, (0, 4, 7, 11)), (10, (0, 4, 7))]
    with pytest.raises(ValueError):
        parse_chords("Am Xyz")
    assert bass_pitch(4) == 28 and bass_pitch(9) == 33 and 28 <= bass_pitch(3) <= 39
    a = Accompanist(lambda: None)
    assert a.frame(0.0, 0.2) == (set(), 0.0) and a.info["state"] == "sin entrada"
    a.configure(chords="Am F", bass="negras", comp="2y4")
    P = 0.5
    n, bar, name = a.notes_at(0.0, P)
    assert n == {33} and (bar, name) == (0, "Am")
    assert a.notes_at(0.9, P)[0] == set()                       # silencio antes de repetir la nota
    assert a.notes_at(1.0, P)[0] == {33} | set(chord_pitches(9, (0, 3, 7)))    # tiempo 2: bajo + acorde
    assert a.notes_at(3.0, P)[0] >= {33 + 7}                    # tiempo 4: la quinta
    assert a.notes_at(4.0, P)[2] == "F" and a.notes_at(8.0, P)[2] == "Am"      # un acorde por compás, en bucle
    a.configure(chords="nada")
    assert a.error and a.chords_text == "Am F"                  # un error no pisa la progresión que andaba


def test_accompaniment_stays_silent_then_enters_on_the_drummers_beat(tmp_path, monkeypatch):
    """De punta a punta con el motor demo: batería de prueba a 120 BPM -> silencio hasta
    enganchar -> el bajo cae sobre el pulso -> al dejar de tocar, vuelve el silencio."""
    monkeypatch.setattr(config, "RECORDINGS_DIR", tmp_path)
    s = JamSession(DemoEngine(), output_factory=audio.NullOutput)
    s.accomp.configure(enabled=True, chords="Am F C G", bass="negras", comp="ninguno")
    s.accomp_log = []
    s.recorder.start()
    s.play()
    t_play0 = time.perf_counter()
    beats = s.live.open_simulated(bpm=120, start_after=1.0, seconds=9.0)
    time.sleep(8.5)
    m = s.meters()
    assert m["accomp"]["state"] == "siguiendo" and abs(m["accomp"]["bpm"] - 120) < 2, m["accomp"]
    assert m["underruns"] <= 1
    time.sleep(5.5)                                             # la batería paró a los 10 s
    m2 = s.meters()
    log = list(s.accomp_log)
    s.stop()
    assert m2["accomp"]["state"] == "esperando", m2["accomp"]
    # ataques del bajo: cuadros donde aparece una nota que no estaba en el cuadro anterior
    onsets = [t for (t, n), (_, prev) in zip(log[1:], log[:-1]) if n - prev]
    assert len(onsets) >= 8
    first = onsets[0] - beats[0]
    assert 3.5 < first < 6.5, first                             # entra recién al enganchar, en un comienzo de compás
    k = np.round((np.array(onsets) - beats[0]) / 0.5)
    err = np.array(onsets) - (beats[0] + k * 0.5)
    assert np.abs(err).max() < 0.06 and abs(np.median(err)) < 0.03, err   # sobre el pulso (cuadros de 40 ms)
    assert int(k[0]) % 4 == 0                                   # el primer golpe fue el 1: entra en un 1
    # sin música de fondo: el audio es silencio antes de entrar y después de que para la batería
    import soundfile as sf
    x, sr = sf.read(str(tmp_path / s.recorder.last["file"]))
    lead = onsets[0] - t_play0
    assert np.abs(x[: int((lead - 0.6) * sr)]).max() < 1e-4
    assert np.abs(x[int((lead + 0.3) * sr): int((lead + 3) * sr)]).max() > 0.05
    assert np.abs(x[-int(1.0 * sr):]).max() < 1e-4
    s.close()
