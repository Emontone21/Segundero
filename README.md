# MRT2 Jam para Windows

Jam en tiempo real con **Magenta RealTime 2** en una PC con Windows y GPU NVIDIA: música que
se genera sin parar y sigue en vivo las notas que tocás (MIDI o teclado de la computadora) y
una mezcla de estilos de texto o audio. Salida estéreo a 48 kHz.

Usa el port oficial en PyTorch del Space
[magenta-community/magenta-rt-jam](https://huggingface.co/spaces/magenta-community/magenta-rt-jam)
como dependencia sin modificar, con los pesos de
[google/magenta-realtime-2](https://huggingface.co/google/magenta-realtime-2).

> **Estado de las pruebas.** Esta app se escribió y probó en un entorno Linux **sin GPU y sin
> los pesos del modelo**. Está probado: toda la cadena de la app con un motor de demostración
> (audio simulado, notas, estilos, medidores, grabación, interfaz) y las llamadas al port real
> con pesos al azar en CPU. **No está probado todavía**: el modelo real en una GPU, la salida
> WASAPI, la entrada de audio en vivo con una interfaz real, un teclado MIDI físico y los `.bat`. Los tiempos que figuran abajo son los medidos
> por terceros en una RTX 4070; los de tu equipo los da `benchmark.bat`.

## Requisitos

- Windows 10/11, GPU NVIDIA con driver al día. Referencia: RTX 4070 (12 GB).
- Python 3.11 y git: si faltan, `install.bat` los instala solo con winget (incluido en Windows 11).
- Una cuenta de Hugging Face con los términos de `google/magenta-realtime-2` aceptados.

## Instalación

1. Configurá tu token de Hugging Face como variable de entorno (no se guarda en ningún archivo
   del proyecto ni se pasa por argumento). En una terminal:

   ```bat
   setx HF_TOKEN tu_token
   ```

   Cerrá esa terminal y abrí una nueva para que tome el valor.
2. Doble clic en **`install.bat`**. Clona el Space en `vendor\` (sin archivos pesados), crea el
   entorno `.venv`, instala las dependencias y PyTorch 2.6.0 (cu124), muestra tu GPU y descarga
   `mrt2_small` (~1,1 GB) y MusicCoCa.
3. Doble clic en **`benchmark.bat`**: genera 60 s y dice si tu equipo llega a tiempo real.
4. Doble clic en **`run.bat`**: carga el modelo (la primera compilación tarda 30-60 s) y abre
   `http://127.0.0.1:7860` en el navegador.

Sin pesos ni GPU podés probar audio, MIDI e interfaz con `run.bat --demo` (un sintetizador
simple, **no** es el modelo; la interfaz lo indica).

Opciones de `run.bat`: `--model base` (9,2 GB, bajalo antes con
`.venv\Scripts\python -m jamapp.download_weights base`), `--compile steps` (la compilación por
pasos original, si la de cuadro entero diera problemas), `--eager`, `--dtype fp16`,
`--chunk 2`, `--style-device cpu`, `--port 7861`, `--no-browser`.

## Uso

- **Tocar / Parar** y elegí la **salida de audio** (dispositivos WASAPI).
- **MIDI**: elegí tu teclado en "Teclado MIDI" (si hay uno solo se abre solo). El piano de la
  pantalla se toca con el mouse o con las teclas `A W S E D F T G Y H U J K O L P`; `Z`/`X`
  cambian de octava. Soporta pedal de sustain.
- **Estilos**: hasta 6, cada uno con su peso. Se mezclan en vivo con los sliders o arrastrando
  el cursor de la **superficie** (como Collider). El botón **♪ Clip** usa un archivo de audio
  (wav, flac, ogg, mp3) como referencia de estilo en lugar de texto.
- **Acompañar mi ritmo** (batería electrónica por una interfaz como una Focusrite Scarlett):
  ver la sección de abajo. La app queda en silencio, escucha tu batería, detecta el tempo y hace
  entrar bajo y acordes sobre tu pulso.
- **Entrada de audio como estilo**: con el selector al lado de la entrada en "Usar como estilo",
  aparece un estilo "🎙 Entrada en vivo" con su peso; la app analiza los últimos 10 s de lo que
  entra cada 4 s y lleva la música hacia ese carácter (no sigue el tempo).
- **Parámetros**: temperatura, top-k, fuerza del estilo, de las notas y de la batería, ancho
  libre alrededor de tus notas, sin batería, marcar ataques, "solo mis notas", semilla.
- **Medidores**: ms por cuadro (promedio, p95, máximo, contra el límite de 40 ms), latencia
  nota→sonido, colchón, VRAM y cortes. Si no llega a tiempo real aparece un aviso rojo.
- **Grabar** escribe un WAV (48 kHz, estéreo, 24 bits) en `recordings\`.

## Acompañar mi ritmo

Pensado para tocar la batería y que la app ponga el resto de la banda **a tu tempo**, sin música
de fondo antes de que empieces.

1. En "Audio y MIDI", elegí tu interfaz en **Entrada de audio en vivo** y dejá el selector de al
   lado en **Seguir mi ritmo**. Golpeá la batería: la barra de nivel se tiene que mover.
2. En Estilos, escribí qué instrumentos querés, por ejemplo `funk bass and electric piano`.
3. En la tarjeta **Acompañar mi ritmo**: elegí los acordes (uno por compás, por ejemplo
   `Am F C G`, o una progresión de la lista), el patrón del bajo y el de los acordes, y marcá
   **Activar**. Eso también activa "Sin batería", "Marcar ataques" y "Solo mis notas".
4. Apretá **▶ Tocar**. No suena nada. Empezá a tocar **en el tiempo 1**: a los 3-4 segundos la
   app muestra tu tempo y entra en el siguiente comienzo de compás. Si dejás de tocar unos
   3 segundos, se calla y espera.

Controles: **÷2 / ×2** si muestra la mitad o el doble de tu tempo (pasa por debajo de ~72 y por
encima de ~160 BPM); **El 1 es ahora** si los cambios de acorde caen corridos; **Ajuste fino**
para adelantar o atrasar el acompañamiento unos milisegundos.

**Qué es y qué no es.** Magenta RealTime 2 no escucha audio, así que no puede seguirte por sí
solo. Acá el tempo lo detecta la app (`jamapp/rhythm.py`), que escribe un bajo y unos acordes
sobre tu pulso con la progresión que elegiste; el modelo los toca con el sonido del estilo. No
inventa las partes escuchándote, no sigue tus cortes ni tus dinámicas, y solo maneja 4/4. El
acompañamiento que de verdad escucha y responde es **Magenta RealTime 3**: existe para Windows
(por ejemplo `Kokumum/live-jam-mrt3-windows` y el port PyTorch `magenta-community/magenta-realtime-3`),
pero pide una GPU NVIDIA de 12 GB o más; en una de 6 GB no entra. Se puede probar en el navegador
en el Space `magenta-community/magenta-rt3`.

Estado de las pruebas: el seguidor de tempo está probado con baterías sintéticas (rock, funk,
shuffle, medio tiempo, 74-158 BPM, con variaciones humanas) y da 1-3 ms de error sobre el pulso;
la cadena completa está probada con el motor demo y una batería simulada. **No está probado**
con una batería real ni con el modelo real, así que cómo suena musicalmente está por verse.
Para probar sin batería: `run.bat --sim-drummer 110`.

## Arquitectura

```
teclado MIDI ──(python-rtmidi)──┐
piano en el navegador ─(WebSocket)─┤→ estado de notas ─┐
estilos (texto/clip/entrada en vivo) → MusicCoCa → 12 tokens ─┤
                                                      ▼
                               hilo de generación (1 cuadro = 40 ms)
                               step_f + decode_stream  [torch.compile, no_grad]
                                                      ▼
                               buffer circular ──▶ callback WASAPI 48 kHz estéreo
                                                      └▶ grabador WAV
```

Es la **opción A**: backend en Python con interfaz web local. El audio y el MIDI físico **no**
pasan por el navegador (salen y entran por el backend), así que el navegador solo dibuja y no
suma latencia. Una ventana de escritorio (opción B, PySide6) se puede montar encima del mismo
backend sin cambiarlo.

- `jamapp/engine.py` — motor real y motor demo.
- `jamapp/session.py` — hilo de generación, transporte y medidores.
- `jamapp/audio.py` — buffer circular y salida WASAPI.
- `jamapp/inputs.py` — notas, MIDI, mezcla de estilos, entrada de audio, grabación.
- `jamapp/rhythm.py` — seguidor de tempo y acompañamiento (bajo y acordes sobre el pulso).
- `jamapp/server.py` + `jamapp/web/` — servidor local e interfaz.
- `jamapp/patches.py` — todo lo que se corrige o acelera sobre el port (ver abajo).

### Latencia de punta a punta (tecla → sonido)

| Tramo | Tiempo |
|---|---|
| MIDI → estado de notas | ~1 ms |
| Espera hasta que arranca el cuadro siguiente | 0-40 ms (20 en promedio) |
| Colchón de salida (configurable, 80 ms por defecto; incluye generar el cuadro) | ~80 ms |
| Retraso propio del decodificador de audio | 40 ms (1 cuadro) |
| Salida WASAPI en modo compartido | ~10-30 ms |
| **Total estimado** | **~150-190 ms** |

Es una **estimación**: la parte del modelo y de WASAPI no se pudo medir sin tu hardware. La app
mide el valor real en tu equipo y lo muestra en "latencia nota→sonido" (lectura de las notas →
parlante, más los 20 ms de espera promedio). Si supera 200 ms, bajá el colchón; si hay cortes,
subilo. Las notas más cortas que un cuadro no se pierden: quedan retenidas hasta el cuadro
siguiente.

## Parches sobre el port (sin tocar su código)

Están en [`jamapp/patches.py`](jamapp/patches.py), se aplican en tiempo de ejecución:

1. **`torch.set_grad_enabled(False)` en cada hilo** que usa el modelo. En el port, `step_f` y
   `encode` no llevan `no_grad`; sin esto la VRAM crece ~17 MB por cuadro hasta agotarse.
2. **`torch.compile(dynamic=True)`** de las dos funciones por cuadro, conectadas con la API
   pública `apply_compiled`. AOTInductor no se usa (no funciona en Windows).
4. **Cuadro entero en un solo grafo** (`--compile frame`, por defecto): el paso temporal, los 12
   codebooks y el muestreo se compilan juntos en lugar de en 13 llamadas con operaciones sueltas
   en el medio. Da los mismos tokens que el port (hay una prueba que lo verifica). Si falla, la
   app cae sola a la compilación por pasos y lo avisa.
5. **Decodificador de audio compilado y verificado**: al cargar se compila el decodificador del
   port y se compara su salida con la original en tu GPU; si no coincide o falla, se usa el
   original y se avisa. El benchmark muestra `decodificador compiled` o `eager`.
3. **Calentamiento completo al arrancar** (todos los largos de la caché KV), para que no haya
   recompilaciones con pausas de segundos mientras tocás.

Si `torch.compile` falla, la app **no baja la calidad en silencio**: sigue en modo eager y lo
avisa en la consola y en la interfaz (eager no llega a tiempo real en una RTX 4070).

Datos de referencia (RTX 4070, medidos por
[babakarto/magenta-rt-local-windows](https://huggingface.co/babakarto/magenta-rt-local-windows)):
`mrt2_small` compilado ~24 ms por cuadro, eager ~70 ms; `mrt2_base` no entra junto con small en
12 GB. Se usa PyTorch 2.6.0 a propósito (2.8 se queda sin memoria en eager y pide MSVC para
compilar).

## Benchmark

`benchmark.bat` (o `.venv\Scripts\python -m jamapp.benchmark --seconds 60`) usa el mismo hilo
de generación y el mismo buffer que la app, con un reloj en lugar de la placa de audio, y cambia
notas cada 0,5 s. Informa ms por cuadro (promedio, p50, p95, p99, máximo), VRAM al inicio y al
final, cortes y un veredicto. Guarda el detalle en `benchmarks\`. Si el p95 supera 40 ms sugiere
qué probar (`--chunk`, `--buffer-ms`, `--dtype`).

## Problemas frecuentes

- **"torch.compile falló ... Cannot find a working triton installation"**: falta Triton. Ejecutá
  `.venv\Scripts\python -m pip install "triton-windows<3.3"` (o `git pull` y de nuevo `install.bat`).
  Sin compilar, el modelo es varias veces más lento y no llega a tiempo real.
- **"Faltan los pesos"**: falta `HF_TOKEN` o no aceptaste los términos del modelo.
- **"PyTorch no ve una GPU CUDA"**: driver viejo o torch sin CUDA; volvé a ejecutar `install.bat`.
- **Cortes al tocar**: cerrá otros programas que usen la GPU, subí el colchón o probá `--chunk 2`.
- **No aparece el teclado MIDI**: conectalo y tocá ↻; otro programa puede tenerlo tomado.
- **El Space cambió y algo se rompe**: `install.bat` fija el commit con el que se escribió la app
  (`dfd4eb6`).

## Pruebas

```bat
.venv\Scripts\python -m pip install pytest httpx
.venv\Scripts\python -m pytest tests
```

## Licencia y atribución

El código de este repositorio se publica bajo **Apache-2.0** ([LICENSE](LICENSE)). Magenta
RealTime 2, su port PyTorch y las apps Jam y Collider son de **Google LLC** (código Apache-2.0,
pesos CC-BY 4.0 con términos de uso adicionales); ver [NOTICE](NOTICE). Este proyecto es
independiente y no está afiliado a Google.

Según los términos del modelo: usalo de forma responsable, no generes contenido que infrinja
derechos de terceros; Google no reclama derechos sobre lo que generes y vos sos responsable de
esas salidas y de su uso.
