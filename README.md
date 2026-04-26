# Detection With Map — Diploma MVP

Этот репозиторий содержит MVP для темы диплома:
**«Разработка отказоустойчивой распределенной системы анализа видеопотоков с БПЛА на основе микросервисной архитектуры и компьютерного зрения»**.

## 1) Локальный режим (один скрипт)

Основной скрипт:
- `detect_people_map.py`

Входные данные:
- видео в `data/video`
- SRT в `data/srt` (или извлекается из MP4, если внутри есть subtitle-трек DJI)

## 2) Микросервисный MVP

Добавлены сервисы:
- `services/api/app.py` — API для постановки задач
- `services/worker/worker.py` — worker, который обрабатывает задачи
- `rabbitmq` — брокер очереди
- `docker-compose.microservices.yml` — поднимает всё вместе

### Что демонстрирует отказоустойчивость

- Асинхронная очередь задач (`RabbitMQ`)
- Повторные попытки (`MAX_RETRIES`)
- DLQ (`video_jobs_dlq`) для окончательно упавших задач
- `ack` только после успешной обработки

### Быстрый старт микросервисов

```bash
docker compose -f docker-compose.microservices.yml up --build
```

API будет на:
- `http://localhost:8000`
- Swagger: `http://localhost:8000/docs`

Поставить задачу:

```bash
curl -X POST "http://localhost:8000/jobs" \
  -H "Content-Type: application/json" \
  -d '{
    "video_name": "DJI_0569.mp4",
    "model_path": "models/runs_search/sard_finetune_e100/weights/best.pt",
    "conf": 0.5
  }'
```

Проверить статус:

```bash
curl "http://localhost:8000/jobs/<JOB_ID>"
```

Статус очереди и числа задач по состояниям:

```bash
curl "http://localhost:8000/queue/status"
```

## 3) Структура данных для пользователя

- `data/video` — входные видео
- `data/srt` — входные/извлечённые SRT
- `map_output` — результаты (каждый запуск в отдельной папке `video_timestamp`/`video_jobid`)

## 4) Замечания

- Для GPU-ускорения инференса контейнер worker нужно запускать с доступом к NVIDIA runtime.
- В текущем MVP хранилище статусов задач — JSON-файлы в `jobs/`. Для продакшна лучше Postgres/Redis.
