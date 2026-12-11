"""Servidor local (FastAPI): sirve la interfaz y un WebSocket de control + medidores."""
import asyncio
import json

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import audio, config
from .inputs import MidiInput, decode_audio_clip

PRESETS = [
    "warm jazz piano trio", "lo-fi hip hop with vinyl crackle", "ambient synth pads", "funk bass and drums",
    "acoustic guitar folk", "deep house groove", "orchestral strings, cinematic", "bossa nova nylon guitar",
    "80s synthwave", "afrobeat percussion", "minimal techno", "dub reggae", "string quartet", "trap beat with 808s",
]


def create_app(session):
    app = FastAPI(title="MRT2 Jam para Windows")
    app.mount("/static", StaticFiles(directory=str(config.WEB_DIR)), name="static")

    @app.get("/")
    async def index():
        return FileResponse(str(config.WEB_DIR / "index.html"), headers={"Cache-Control": "no-store"})

    @app.get("/api/state")
    async def state():
        outs, out_err = await asyncio.to_thread(audio.list_outputs)
        ports, midi_err = await asyncio.to_thread(MidiInput.list_ports)
        ins, _ = await asyncio.to_thread(audio.list_inputs)
        return {"engine": session.engine.info(), "controls": session.controls,
                "outputs": outs, "outputs_error": out_err, "device": session.device,
                "midi_ports": ports, "midi_error": midi_err, "midi": session.midi.name,
                "inputs": ins, "input": session.live.device, "input_mode": session.live.mode,
                "accomp": session.accomp.settings(),
                "styles": session.styles.slots, "presets": PRESETS, "playing": session.playing}

    @app.post("/api/style-audio/{slot_id}")
    async def style_audio(slot_id: str, request: Request, name: str = "clip"):
        data = await request.body()
        if len(data) > 60 * 2**20:
            raise HTTPException(413, "El archivo supera los 60 MB.")
        try:
            samples, sr = await asyncio.to_thread(decode_audio_clip, data)
            await asyncio.to_thread(session.styles.set_audio, slot_id, name[:80], samples, sr)
        except Exception as e:
            raise HTTPException(400, f"No pude usar ese audio: {e}")
        return {"ok": True, "name": name, "seconds": round(len(samples) / sr, 1)}

    @app.delete("/api/style-audio/{slot_id}")
    async def style_audio_delete(slot_id: str):
        session.styles.clear_audio(slot_id)
        return {"ok": True}

    @app.get("/recordings/{name}")
    async def recording(name: str):
        p = (config.RECORDINGS_DIR / name).resolve()
        if p.parent != config.RECORDINGS_DIR.resolve() or p.suffix != ".wav" or not p.is_file():
            raise HTTPException(404)
        return FileResponse(str(p), media_type="audio/wav", filename=p.name)

    def handle(msg):
        """Mensajes de control. Los que abren dispositivos se ejecutan fuera del loop."""
        t = msg.get("type")
        if t == "note":
            (session.notes.on if msg.get("on") else session.notes.off)(msg.get("pitch", -1), "ui")
        elif t == "set":
            session.set_controls(**msg.get("values", {}))
        elif t == "styles":
            session.styles.set_slots(msg.get("slots", []))
        elif t == "play":
            session.play(msg.get("device"))
        elif t == "stop":
            session.stop()
        elif t == "output":
            session.set_output(msg.get("device"))
        elif t == "midi":
            session.midi.open(msg.get("name"))
        elif t == "input":
            session.live.open(msg.get("device"), msg.get("mode"))
        elif t == "accomp":
            session.accomp.configure(**msg.get("values", {}))
        elif t == "tempo":                                   # el usuario corrige: doble o mitad
            if session.live.tracker is not None:
                session.live.tracker.prefer(2.0 if msg.get("factor") == 2 else 0.5)
        elif t == "anchor":                                  # "el 1 es ahora"
            if session.live.tracker is not None:
                import time
                session.live.tracker.anchor(time.perf_counter())
        elif t == "record":
            session.recorder.start() if msg.get("on") else session.recorder.stop()
        elif t == "reset":
            session.reset()
        elif t == "panic":
            session.notes.clear()

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()

        async def push():
            while True:
                await sock.send_text(json.dumps({"type": "meters", **session.meters()}))
                await asyncio.sleep(0.1)
        task = asyncio.create_task(push())
        try:
            while True:
                msg = json.loads(await sock.receive_text())
                try:
                    if msg.get("type") in ("note", "set", "styles", "reset", "panic", "accomp", "tempo", "anchor"):
                        handle(msg)                          # rápido: directo, sin saltar de hilo
                    else:
                        await asyncio.to_thread(handle, msg)
                except Exception as e:
                    await sock.send_text(json.dumps({"type": "error", "message": str(e)}))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            task.cancel()
            session.notes.clear("ui")                        # que no queden notas colgadas del navegador

    return app
