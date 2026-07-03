## Запуск через Docker

### Требования

- NVIDIA GPU + установленный драйвер
- Docker + Docker Compose v2
- Node.js 20+ (для разработки фронтенда; для Docker не нужно — multi-stage сборка)
- NVIDIA Container Toolkit (для GPU в контейнерах):
  ```bash
  sudo apt-get install -y nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
  # проверка
  docker run --rm --gpus=all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
  ```

### Шаги

```bash
cp .env.example .env

docker compose up --build -d
docker compose ps
docker compose logs -f backend
```

Дальше надо открыть **http://localhost:8080**

## Перезапуск и пересборка

```bash
# Полный старт
docker compose up -d --build

# frontend/src/
cd frontend && npm run build && cd ..
docker compose up -d --build backend

# backend/app/
docker compose up -d --build backend

# Остановить всё
docker compose down

# Проверить GPU в контейнерах
docker exec whisper-live nvidia-smi
docker exec kokoro-tts nvidia-smi
```

## Локальная разработка backend

```bash
cd backend
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt

uvicorn app.main:app --reload --port 8080

pytest
pytest --cov=app --cov-report=term-missing  
```

## Конфигурация

Все параметры в `.env` (см. `.env.example`):

## Протокол WebSocket

JSON-сообщения (аудио в base64):

- **Клиент → Сервер:** `{"type":"audio","data":"<b64 PCM Int16>","rms":0.12}` | `{"type":"stop"}`
- **Сервер → Клиент:** `{"type":"status","state":"connected|listening|transcribing|error"}` | `{"type":"text","ru":"…","fr":"…"}` | `{"type":"audio","data":"<b64>","format":"mp3"}`

## Что исправлено относительно исходного плана

- `restart: unless` → `restart: unless-stopped`
- REST API Whisper слушает на порту **8000** (не 9000); compose маппит `9000:8000`
- Образы требуют API-key auth — добавлены `WHISPER_API_KEY`/`KOKORO_API_KEY`, backend шлёт `Authorization: Bearer`
- Голос TTS для французского — `ff_siwis` (не `fr_FR-solene`; список через `GET /v1/voices`)
- Воспроизведение аудио в браузере: `decodeAudioData` вызывается корректно (Promise, ArrayBuffer)
- Аудио кодируется в base64 вместо hex (~33% экономия трафика)
- HTTP-клиенты (`httpx.AsyncClient`, `AsyncOpenAI`) создаются один раз и переиспользуются (было — новый клиент на каждый запрос)
- `setInterval` отправки аудио корректно очищается при остановке
- Healthcheck'и контейнеров используют auth-заголовок и корректные эндпоинты
- Ошибки внешних сервисов обрабатываются без падения пайплайна
- Весь backend покрыт unit- и интеграционными тестами (88 тестов, 95% покрытие)
- VAD-фильтр: отсев тишины, кликов клавиатуры и галлюцинаций Whisper ("Аааааа")
- Асинхронный пайплайн: STT фразы N+1 идёт пока TTS фразы N играет в браузере
- Очередь воспроизведения в браузере: фразы не накладываются друг на друга
- React-фронтенд (Vite), multi-stage Dockerfile