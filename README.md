# Sensory Hub Server

> **Servidor Sensorial Unificado y Autónomo de Percepción Local**  
> Motor de alto rendimiento en FastAPI que consolida **STT (Reconocimiento de Voz)**, **TTS (Síntesis de Voz Neuronal)**, **Visión Multimodal** y **OCR (Detección de Texto y UI Grounding)** en un único proceso optimizado en el puerto **`8888`**.

---

## Arquitectura y Capacidades

| Módulo | Motor / Backend | Endpoint REST | Descripción |
| :--- | :--- | :--- | :--- |
| **STT** | Sherpa-ONNX / Whisper-Base | `POST /v1/audio/transcriptions`<br/>`POST /v1/audio/transcribe-json`<br/>`POST /stt` | Transcripción OpenAI-compatible con `SENSORY_CPU_THREADS` configurable, chunking automático por pausas para audios $>28\text{ s}$ (límite de seguridad $90\text{ s}$, HTTP `413`) y preprocesamiento fuera del event loop. |
| **TTS** | Piper ONNX (default) + Kokoro ONNX (opcional, carga diferida) | `POST /v1/audio/speech`<br/>`POST /tts`<br/>`GET /v1/audio/voices` | `PiperEngine` (`piper_f`, 22,050 Hz) como motor por defecto ultrarrápido en CPU. Si existen `models/kokoro/{kokoro-v1.0.int8.onnx,voices-v1.0.bin}` y `kokoro-onnx`, expone `kokoro_anime` (`KokoroEngine`, 24,000 Hz, mezcla `70% ef_dora + 30% jf_alpha`) con inicialización lazy al primer uso. |
| **Visión** | Qwen2-VL / RapidOCR UI Grounding | `POST /v1/vision/inspect`<br/>`POST /v1/vision/locate-ui` | Inspección visual de capturas y localización de elementos de interfaz. |
| **OCR** | RapidOCR (ONNX Runtime) | `POST /v1/ocr/image`<br/>`POST /v1/ocr/base64` | Extracción de texto y bounding boxes `[xmin, ymin, xmax, ymax]` en $<30\text{ ms}$. |
| **Health** | Diagnóstico en tiempo real | `GET /health` | Estado del servicio, motor TTS activo y disponibilidad de modelos (`stt`, `piper`, `kokoro`, `tts`). |

---

## Motores TTS y Aprovisionamiento

| Motor | Voz / ID | Sample Rate | Requisitos | Comportamiento |
| :--- | :--- | :--- | :--- | :--- |
| **`PiperEngine`** *(por defecto)* | `piper_f` (español femenino) | 22,050 Hz | Pesos Piper ONNX en `models/piper/` | Cargado al arranque. Síntesis local ultrarrápida en CPU con baja latencia y mínimo consumo de RAM. |
| **`KokoroEngine`** *(opcional, lazy)* | `kokoro_anime` (`70% ef_dora + 30% jf_alpha`) | 24,000 Hz | Paquete `kokoro-onnx` instalado + `models/kokoro/kokoro-v1.0.int8.onnx` y `models/kokoro/voices-v1.0.bin` | Detección automática por presencia de archivos y dependencia; se inicializa de forma diferida (lazy) solo al solicitar `kokoro_anime`, sin coste de RAM en arranque. |

---

## Inicio Rápido

### 1. Descargar Pesos de Modelos

```bash
./download_models.sh
```

Para habilitar además la voz opcional `kokoro_anime`, instala `kokoro-onnx` y coloca los pesos `kokoro-v1.0.int8.onnx` y `voices-v1.0.bin` en `models/kokoro/`.

---

### 2. Ejecutar el Servidor

#### Opción A: Con el Script de Arranque (Recomendado)
```bash
./run_sensory_server.sh
```

#### Opción B: Con Nix (NixOS / Linux)
```bash
nix-shell --run "./run_sensory_server.sh"
```

#### Opción C: Con Entorno Virtual Python
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python app.py
```

#### Opción D: Con Contenedor Docker
```bash
docker build -t sensory-hub-server .
docker run -d -p 8888:8888 --name sensory-hub-server sensory-hub-server
```

---

## Características del Pipeline de Audio

1. **Síntesis por Defecto con Piper ONNX (`piper_f`, 22,050 Hz):**
   - Respuestas PCM 16-bit con encabezado `Content-Type: audio/pcm; rate=22050` y `X-TTS-Sample-Rate: 22050`.
   - Aislamiento de exclusión mutua para llamadas no reentrantes de `libespeak-ng` / Piper.
2. **Voice Blending Neuronal Opcional con Kokoro ONNX (`kokoro_anime`, 24,000 Hz):**
   - Carga diferida (`KokoroEngine`) cuando `kokoro-onnx` y `models/kokoro/{kokoro-v1.0.int8.onnx,voices-v1.0.bin}` están presentes.
   - Interpolación en espacio latente: `70% ef_dora` (español nativo) + `30% jf_alpha` (timbre suave), entregando PCM 16-bit a `24000` Hz (`Content-Type: audio/pcm; rate=24000`).
3. **Concurrencia Segura y Control de Hilos CPU:**
   - Número de hilos configurable mediante `SENSORY_CPU_THREADS` (por defecto `min(4, os.cpu_count() or 2)`).
   - Cancelación inmediata de síntesis activa vía `POST /v1/audio/speech/abort` (y compatibilidad `POST /tts/abort`).

---

## Verificación de Salud

```bash
curl http://localhost:8888/health
```

Respuesta esperada:
```json
{
  "status": "ok",
  "service": "sensory-hub",
  "active_engine": "piper",
  "stt_ready": true,
  "tts_ready": true,
  "port": 8888,
  "models": {
    "stt": true,
    "piper": true,
    "kokoro": true,
    "tts": true
  },
  "modules": {
    "stt": "Sherpa-ONNX / Whisper-Base",
    "tts": "Piper ONNX (100% Local Female Voice)",
    "vision": "RapidOCR ONNX UI Grounding",
    "ocr": "RapidOCR ONNX"
  }
}
```

---

## Licencia

MIT License.
