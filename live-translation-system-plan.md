# 🔴 Живой Перевод Голоса: Полный План Реализации

## Архитектура Системы

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              БРАУЗЕР (Web UI)                                │
│  ┌──────────┐                                              ┌──────────────┐  │
│  │ Микрофон │ ──── audio chunks (WebSocket) ──────────────→│              │  │
│  └──────────┘                                              │  Аудио Выход │  │
│                                                            │  (спикер)     │  │
│                                                            └──────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┐
│
│  ┌─────────────────────────────────────────────────────────────┐              │
│  │          КОНТЕЙНЕР 3: Python Backend (FastAPI)              │              │
│  │                                                             │              │
│  │  1. Получает аудио → отправляет в Whisper Live (STT)       │              │
│  │  2. Получает текст (RU) → отправляет в LLM (перевод FR)    │              │
│  │  3. Получает текст (FR) → отправляет в Kokoro (TTS)        │              │
│  │  4. Получает аудио → возвращает в браузер                   │              │
│  └─────────────────────────────────────────────────────────────┘              │
│       │                │                      │                               │
│       ▼                ▼                      ▼                               │
│  ┌───────────┐   ┌───────────┐         ┌───────────┐                          │
│  │ КОНТЕЙНЕР │   │ ВНЕШНИЙ   │         │ КОНТЕЙНЕР │                          │
│  │ КОНТЕЙНЕР 1│   │ СЕРВЕР    │         │ КОНТЕЙНЕР │                          │
│  │ WHISPER   │   │ OPENAI-   │         │ КОНТЕЙНЕР │                          │
│  │ LIVE (STT)│   │ COMPATIBLE│         │ КОНТЕЙНЕР │                          │
│  │ REST API  │   │ API (LLM) │         │ КОНТЕЙНЕР │                          │
│  └───────────┘   └───────────┘         └───────────┘                          │
│       │                                              │                        │
│       │ GPU: CUDA                                    │ GPU: CUDA              │
│       │ hwdsl2/whisper-live-server:cuda              │ hwdsl2/kokoro-server:cuda│
│       │ Порт 9000                                    │ Порт 8880              │
└───────────────────────────────────────────────────────────────────────────────┘
```

**Поток данных:**
```
Микрофон → [аудио чанки] → Python Backend → Whisper Live (STT) → текст RU
→ LLM API (перевод) → текст FR → Kokoro (TTS) → аудио FR → Браузер → Динамик
```

---

## Фаза 1: Подготовка Окружения

### Шаг 1. Установить NVIDIA Driver + Docker с CUDA поддержкой

```bash
# Проверить GPU видна ли системе
nvidia-smi

# Установить Docker Engine (если нет)
sudo apt-get update
sudo apt-get install -y docker.io

# Установить NVIDIA Container Toolkit для GPU доступа
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -sL https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-key adv --fetch-keys https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.gpg
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Проверить что GPU видна в докере
docker run --rm --gpus=all nvidia/cuda:12.2-base-ubuntu22.04 nvidia-smi

# Установить Docker Compose v2
sudo apt-get install -y docker-compose-plugin
docker compose version
```

### Шаг 2. Создать структуру проекта

```
live-translation/
├── docker-compose.yml          # Собирает все 3 контейнера
├── .env                        # Переменные окружения (LLM API ключ и т.д.)
├── whisper/                    # Конфиг для Whisper Live (STT)
├── kokoro/                     # Конфиг для Kokoro TTS
├── backend/                    # Ваш Python бэкенд
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── main.py                 # Главный файл FastAPI
│   ├── translator.py           # LLM перевод с контекстом
│   ├── stt_client.py           # Клиент для Whisper Live
│   ├── tts_client.py           # Клиент для Kokoro TTS
│   ├── static/
│   │   └── index.html          # Веб-страница с микрофоном
│   └── utils/
│       └── vad.py              # Voice Activity Detection (VAD)
```

Создаём папку и структуру:

```bash
mkdir -p live-translation/{whisper,kokoro,backend/{static,utils}}
cd live-translation
```

---

## Фаза 2: Контейнер Whisper Live (Speech-to-Text)

### Шаг 3. Создать конфигурацию Whisper

Файл: `docker-compose.yml` (начинаем с первого сервиса):

```yaml
services:
  whisper-live:
    image: hwdsl2/whisper-live-server:cuda
    container_name: whisper-live
    ports:
      - "9000:9000"
    environment:
      - WHISPER_MODEL=base              # Для RTX 5070 можно: small, medium
      - WHISPER_LANG=ru                 # Язык ввода
      - WHISPER_DEVICE=cuda             # Использовать GPU
      - WHISPER_FPS=15                 # Скорость обработки
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9000/v1/audio/transcriptions"]
      interval: 10s
      timeout: 5s
      retries: 3
    restart: unless
```

**Важные параметры:**
- **WHISPER_MODEL**: Начните с `base` (быстрее, лучше для чанков 1-3 сек). Если RTX 5070 тянет — попробуйте `small` или даже `medium`
- **WHISPER_LANG=ru** — фиксированный язык ввода (русский). Это ускоряет обработку
- Порт **9000** — REST API для транскрипции

**API Endpoint для использования:**
```bash
# Транскрибировать аудио файл
curl http://localhost:9000/v1/audio/transcriptions \
  -F "file=@chunk.wav" \
  -F "model=base" \
  -F "language=ru"

# Возвращает JSON:
# {"text": "Привет, как дела?"}
```

---

## Фаза 3: Контейнер Kokoro (Text-to-Speech)

### Шаг 4. Создать конфигурацию Kokoro

Добавить в `docker-compose.yml`:

```yaml
  kokoro:
    image: hwdsl2/kokoro-server:cuda
    container_name: kokoro-tts
    ports:
      - "8880:8880"
    environment:
      - KOKORO_DEVICE=cuda
    volumes:
      - kokoro-data:/app/data        # Кэширование моделей
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8880/v1/audio/speech"]
      interval: 10s
      timeout: 5s
      retries: 3
    restart: unless

volumes:
  kokoro-data:
```

**Важно:** Kokoro поддерживает 54 голоса на 9 языках, включая **французский**. Для французского языка нужно выбрать подходящий голос.

**API Endpoint для использования:**
```bash
# Синтез речи из текста (французский голос)
curl -X POST http://localhost:8880/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "kokoro",
    "input": "Bonjour, comment allez-vous ?",
    "voice": "fr_FR-solene",
    "response_format": "mp3",
    "speed": 1.0
  }' \
  --output output.mp3
```

---

## Фаза 4: Python Бэкенд (Ваш Контейнер)

### Шаг 5. Создать Dockerfile бэкенда

Файл: `backend/Dockerfile`

```dockerfile
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080", "--log-level", "info"]
```

### Шаг 6. Зависимости

Файл: `backend/requirements.txt`

```
fastapi==0.115.0
uvicorn==0.31.0
websockets==13.0
httpx==0.28.0
openai==1.55.0
pydub==1.0.7
numpy==2.1.0
scipy==1.14.0
python-dotenv==1.0.1
soundfile==0.13.0
```

### Шаг 7. Создать основной файл FastAPI

Файл: `backend/main.py`

```python
import asyncio
import json
import io
import wave
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from openai import AsyncOpenAI

from stt_client import STTClient
from tts_client import TTSClient
from translator import Translator

app = FastAPI(title="Live Voice Translator")
app.mount("/static", StaticFiles(directory="static"), name="static")

# === Глобальные клиенты ===
stt_client = STTClient(base_url="http://whisper-live:9000")
tts_client = TTSClient(base_url="http://kokoro:8880")
llm_client = AsyncOpenAI(base_url="http://llm-server:80", api_key="your-key")
translator = Translator(llm_client)

@app.get("/")
def index():
    return FileResponse("static/index.html")

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    audio_buffer = []  # Накапливаем PCM данные (16-bit, mono, 16000 Hz)

    try:
        while True:
            # 1. Получаем аудио чанк от браузера (JSON с base64 PCM)
            data = await websocket.receive_json()
            chunk = np.frombuffer(
                bytes.fromhex(data["audio"]),
                dtype=np.int16
            )
            audio_buffer.extend(chunk.tolist())

            # 2. Проверяем: достаточно ли данных для транскрипции (VAD или таймер)
            duration = len(audio_buffer) / 16000  # частота 16000 Hz
            is_silence = data.get("silence", False)

            if (is_silence and duration > 0.5) or duration > 3.0:
                # 3. Отправляем накопленное аудио в Whisper (STT)
                ru_text = await stt_client.transcribe(audio_buffer, sr=16000)
                audio_buffer.clear()

                if ru_text.strip():
                    # 4. Переводим RU → FR через LLM (с контекстом)
                    fr_text = await translator.translate(ru_text, src="ru", tgt="fr")

                    # 5. Синтезируем французскую речь через Kokoro
                    audio_bytes = await tts_client.synthesize(fr_text, voice="fr_FR-solene")

                    # 6. Отправляем аудио обратно в браузер
                    await websocket.send_json({
                        "type": "audio",
                        "audio": audio_bytes.hex()
                    })

                    # Также отправляем текст для отображения
                    await websocket.send_json({
                        "type": "text",
                        "ru": ru_text,
                        "fr": fr_text,
                    })

    except WebSocketDisconnect:
        print("Клиент отключился")
```

### Шаг 8. Клиент для Whisper (STT)

Файл: `backend/stt_client.py`

```python
import io
import wave
import numpy as np
import httpx

class STTClient:
    def __init__(self, base_url: str):
        self.base_url = base_url
        self.timeout = httpx.Timeout(10.0)

    async def transcribe(self, audio_buffer: list, sr: int = 16000) -> str:
        """Преобразовать PCM аудио буфер в текст через Whisper REST API"""
        # Конвертируем список int16 в WAV формат
        pcm_array = np.array(audio_buffer, dtype=np.int16)
        wav_bytes = io.BytesIO()
        with wave.open(wav_bytes, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm_array.tobytes())
        wav_bytes.seek(0)

        # Отправляем POST запрос в Whisper Live
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/v1/audio/transcriptions",
                files={
                    "file": ("chunk.wav", wav_bytes, "audio/wav"),
                    "model": ("", "base"),
                    "language": ("", "ru"),
                },
            )
            response.raise_for_status()
            return response.json()["text"]
```

### Шаг 9. Клиент для Kokoro (TTS)

Файл: `backend/tts_client.py`

```python
import httpx

class TTSClient:
    def __init__(self, base_url: str):
        self.base_url = base_url
        self.timeout = httpx.Timeout(10.0)

    async def synthesize(self, text: str, voice: str = "fr_FR-solene") -> bytes:
        """Синтезировать речь из текста через Kokoro REST API"""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/v1/audio/speech",
                json={
                    "model": "kokoro",
                    "input": text,
                    "voice": voice,
                    "response_format": "mp3",
                    "speed": 1.1,
                },
            )
            response.raise_for_status()
            return response.content
```

### Шаг 10. Переводчик с Контекстом

Файл: `backend/translator.py`

```python
from openai import AsyncOpenAI

class Translator:
    def __init__(self, llm_client: AsyncOpenAI):
        self.client = llm_client
        self.context_window = []  # Пары (RU → FR) для контекста
        self.max_context = 5      # Последних 5 фраз

    async def translate(self, text: str, src: str = "ru", tgt: str = "fr") -> str:
        """Перевести фразу с учетом предыдущего контекста"""
        # Формируем контекст
        context_lines = []
        for ru, fr in self.context_window[-self.max_context:]:
            context_lines.append(f"RU: {ru}\nFR: {fr}")
        context_block = "\n\n".join(context_lines)

        prompt = f"""You are a live voice translator. Translate the following Russian text to French.

Context (previous translations):
---
{context_block}
---

Current text to translate:
{text}

Output ONLY the French translation (no extra text, no quotes)."""

        response = await self.client.chat.completions.create(
            model="gpt-4o",       # Или ваша модель
            messages=[
                {"role": "system", "content": f"Translate {src.upper()} to {tgt.upper()}. Be concise."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=200,
        )

        translated = response.choices[0].message.content.strip()

        # Обновляем контекст
        self.context_window.append((text, translated))
        if len(self.context_window) > self.max_context:
            self.context_window.pop(0)

        return translated

    def reset(self):
        self.context_window.clear()
```

### Шаг 11. Веб-интерфейс

Файл: `backend/static/index.html`

```html
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <title>🎙️ Live Voice Translator</title>
    <style>
        body {
            font-family: 'Segoe UI', sans-serif;
            background: #1a1a2e;
            color: #eee;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            height: 100vh;
            margin: 0;
        }
        h1 { color: #e94560; margin-bottom: 10px; }
        .status { font-size: 1.2em; color: #0f3460; margin: 20px; }
        .texts {
            display: flex;
            gap: 20px;
            margin: 20px;
        }
        .text-box {
            background: #16213e;
            padding: 15px 25px;
            border-radius: 10px;
            min-width: 300px;
            min-height: 60px;
        }
        .text-box h3 { margin: 0 0 10px; font-size: 0.9em; }
        .text-box .content { font-size: 1.1em; color: #e94560; }
        .fr .content { color: #53d769; }
        #startBtn {
            padding: 15px 40px;
            font-size: 1.2em;
            border: none;
            border-radius: 50px;
            background: #e94560;
            color: white;
            cursor: pointer;
            transition: 0.3s;
        }
        #startBtn:hover { background: #c81e45; }
        #latency { font-size: 0.9em; color: #aaa; margin-top: 10px; }
    </style>
</head>
<body>
    <h1>🎙️ Живой Переводчик: RU → FR</h1>
    <div class="status" id="status">Нажмите «Старт»</div>
    <div class="texts">
        <div class="text-box">
            <h3>🇷🇺 Русский</h3>
            <div class="content" id="ruText"></div>
        </div>
        <div class="text-box fr">
            <h3>🇫🇷 Французский</h3>
            <div class="content" id="frText"></div>
        </div>
    </div>
    <button id="startBtn">🎧 Старт</button>
    <div id="latency">Задержка: ~1.5 сек</div>

    <script>
        const wsUrl = `ws://${location.host}/ws`;
        let ws, audioCtx, mediaStream, processor;

        document.getElementById("startBtn").addEventListener("click", toggle);

        async function toggle() {
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.close();
                document.getElementById("status").textContent = "Остановлено";
                document.getElementById("startBtn").textContent = "🎧 Старт";
                return;
            }

            try {
                audioCtx = new AudioContext({ sampleRate: 16000 });
                mediaStream = await navigator.mediaDevices.getUserMedia({
                    audio: { sampleRate: 16000, channelCount: 1, echoCancellation: true }
                });

                // Используем ScriptProcessorNode для чанков
                const source = audioCtx.createMediaStreamSource(mediaStream);
                const destination = audioCtx.createMediaStreamDestination();
                source.connect(destination);

                ws = new WebSocket(wsUrl);
                ws.onopen = () => {
                    document.getElementById("status").textContent = "Подключено";
                    document.getElementById("startBtn").textContent = "⏸️ Стоп";
                    startSending();
                };

                ws.onmessage = (event) => {
                    const data = JSON.parse(event.data);
                    if (data.type === "audio") {
                        playAudio(data.audio);
                    } else if (data.type === "text") {
                        document.getElementById("ruText").textContent = data.ru;
                        document.getElementById("frText").textContent = data.fr;
                    }
                };

                ws.onerror = (err) => console.error("WebSocket error:", err);
                ws.onclose = () => {
                    document.getElementById("status").textContent = "Отключено";
                    document.getElementById("startBtn").textContent = "🎧 Старт";
                };
            } catch (e) {
                document.getElementById("status").textContent = "Ошибка: " + e.message;
            }
        }

        function startSending() {
            // Чанки аудио каждые 500мс отправляем на сервер
            const source = audioCtx.createMediaStreamSource(mediaStream);
            const analyser = audioCtx.createAnalyser();
            analyser.fftSize = 2048;
            source.connect(analyser);

            const bufferLength = analyser.fftSize;
            const dataArray = new Float32Array(bufferLength);

            setInterval(() => {
                analyser.getFloatTimeDomainData(dataArray);
                // Преобразуем в base64 / hex для отправки
                const int16Array = new Int16Array(bufferLength);
                for (let i = 0; i < bufferLength; i++) {
                    int16Array[i] = dataArray[i] * 32767;
                }
                const hex = Array.from(new Uint8Array(int16Array.buffer))
                    .map(b => b.toString(16).padStart(2, "0")).join("");

                ws.send(JSON.stringify({
                    audio: hex,
                    silence: dataArray.reduce((a, b) => a + Math.abs(b), 0) / bufferLength < 0.02
                }));
            }, 500);
        }

        function playAudio(hexData) {
            const bytes = hexToBytes(hexData);
            const buffer = audioCtx.createDecodeAudioData(new Blob([bytes]));
            buffer.then(decoded => {
                const source = audioCtx.createBufferSource();
                source.buffer = decoded;
                source.connect(audioCtx.destination);
                source.start();
            });
        }

        function hexToBytes(hex) {
            const bytes = [];
            for (let i = 0; i < hex.length; i += 2) {
                bytes.push(parseInt(hex.substr(i, 2), 16));
            }
            return new Uint8Array(bytes);
        }
    </script>
</body>
</html>
```

### Шаг 12. Final docker-compose.yml (Собранный)

Файл: `docker-compose.yml` (корневая папка)

```yaml
services:
  whisper-live:
    image: hwdsl2/whisper-live-server:cuda
    container_name: whisper-live
    ports:
      - "9000:9000"
    environment:
      - WHISPER_MODEL=base
      - WHISPER_LANG=ru
      - WHISPER_DEVICE=cuda
      - WHISPER_FPS=15
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9000/v1/audio/transcriptions"]
      interval: 10s
      timeout: 5s
      retries: 3
    restart: unless

  kokoro:
    image: hwdsl2/kokoro-server:cuda
    container_name: kokoro-tts
    ports:
      - "8880:8880"
    environment:
      - KOKORO_DEVICE=cuda
    volumes:
      - kokoro-data:/app/data
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless

  backend:
    build: ./backend
    container_name: translation-backend
    ports:
      - "8080:8080"
    environment:
      - LLM_BASE_URL=${LLM_BASE_URL}
      - LLM_API_KEY=${LLM_API_KEY}
      - LLM_MODEL=${LLM_MODEL}
      - WHISPER_URL=http://whisper-live:9000
      - KOKORO_URL=http://kokoro:8880
    depends_on:
      whisper-live:
        condition: service_healthy
      kokoro:
        condition: service_healthy
    restart: unless

volumes:
  kokoro-data:
```

Файл: `.env`

```env
LLM_BASE_URL=https://your-llm-server.com/v1
LLM_API_KEY=sk-your-api-key
LLM_MODEL=gpt-4o
```

### Шаг 13. Запуск всего

```bash
cd live-translation
docker compose up --build -d

# Проверить статус
docker compose ps

# Посмотреть логи
docker compose logs -f backend
```

Открыть браузер: **http://localhost:8080**

---

## Фаза 5: Оптимизация и Улучшения

### Потенциальные Проблемы и Решения

| Проблема | Решение |
|---|---|
| **Высокая задержка** | Использовать модель `base` вместо `medium`. Чанки по 1-2 сек вместо 3 сек |
| **GPU памяти мало (12 GB)** | Запустить Whisper с `--whisper-model=base` и Kokoro без других процессов. Общая память: ~6-8 GB на GPU |
| **Перевод с потерей контекста** | Добавить систему prompt с контекстом (последние N фраз) + система ролей в LLM prompt |
| **Аудио обрывки на выходе** | Использовать `speed=1.1` в Kokoro для компенсации задержек. Добавить краткую паузу между фразами |
| **Неправильная транскрипция русского** | Убедиться что `WHISPER_LANG=ru` установлен. Попробовать модель `small` для лучшего качества |

### Рекомендации по Моделям для RTX 5070 (12 GB)

- **Whisper**: `base` (33 MB, ~100x скорость) или `small` (24 MB, ~35x скорость)
- Для чанков по 2 секунды модель `base` идеально подойдет
- **Kokoro**: 82 MB модели — очень лёгкая, GPU почти не нагружает

### Как Улучшить Перевод с Контекстом

В файле `translator.py` уже реализована базовая система контекста:
1. Хранятся последние **5 пар** (RU → FR)
2. Передается в LLM как часть prompt
3. LLM понимает контекст диалога

Можно улучшить:
- **Системный промпт**: "You are translating a live conversation between two people..."
- **Named Entities**: Для имен и терминов, добавьте глоссарий
- **Sentence Boundary**: Используйте VAD (Voice Activity Detection) для определения границ фраз

### Возможные Улучшения Архитектуры

1. **SSE (Server-Sent Events)** вместо WebSocket для аудио — проще для потоковой передачи
2. **Web Audio API с AudioWorklet** для более низкой задержки воспроизведения
3. **VAD (Voice Activity Detection)** — более точное определение пауз между словами
4. **Асинхронная обработка** — пока идет синтез речи, уже начинает приходить следующий чанк
5. **Кэширование голосов** — Kokoro кэширует модель, поэтому после первого запуска задержка ~0.5 сек

---

## Быстрый Чеклист

- [ ] Установить Docker + NVIDIA Container Toolkit
- [ ] Создать папку проекта и структуру файлов
- [ ] Создать `docker-compose.yml` с тремя сервисами
- [ ] Создать `.env` с параметрами LLM API
- [ ] Создать `backend/` с Python кодом
- [ ] Запустить: `docker compose up --build -d`
- [ ] Открыть `http://localhost:8080` в браузере
- [ ] Говорить в микрофон → слышать французский голос
- [ ] Отлаживать задержку и качество

---

## Контакты и Ссылки

- **Whisper Live**: <https://github.com/hwdsl2/docker-whisper-live>
- **Kokoro TTS**: <https://github.com/hwdsl2/docker-kokoro>
- **Whisper Live Docker Hub**: <https://hub.docker.com/r/hwdsl2/whisper-live-server>
- **Kokoro Docker Hub**: <https://hub.docker.com/r/hwdsl2/kokoro-server>