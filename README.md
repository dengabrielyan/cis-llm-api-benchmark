# cis-llm-api-benchmark

> **English summary:** Open, reproducible Python CLI benchmark measuring **TTFT (p50/p95 ms)**, **total latency**, **generation throughput (tok/s)**, and **RUB pricing (`₽ / 1M` tokens)** across AI API aggregators serving Russia & CIS (`AggreGate AI`, `Polza.ai`, `RouterAI`, `TKBK`, `BotHub`, `ProxyAPI`, `AltRouter`). Supports keyless `--public-only` pricing/status polling (live CBR FX rate), BYOK `--live` streaming measurements, and zero-network `--dry-run` validation. Works on Python 3.10+ (`httpx` + `asyncio` with stdlib `urllib` fallback).

Открытый и воспроизводимый бенчмарк для сравнения AI API-агрегаторов, работающих из РФ и СНГ без VPN: стоимость 1 млн токенов в рублях (`₽ / 1M`), время до первого токена (**TTFT p50/p95**), полная задержка (**Total Latency**) и скорость генерации (**TPS, tok/s**).

Живые обновляемые данные:
- Таблица сравнения цен в рублях (СБП): [aggregate.surf/pricing/compare](https://aggregate.surf/pricing/compare?utm_source=github&utm_medium=oss&utm_campaign=cis_llm_benchmark)
- Живой статус моделей, TTFT и TPS: [aggregate.surf/status](https://aggregate.surf/status?utm_source=github&utm_medium=oss&utm_campaign=cis_llm_benchmark)

---

## Быстрый старт

```bash
git clone https://github.com/aggregate-surf/cis-llm-api-benchmark.git
cd cis-llm-api-benchmark

# Опционально (для --live рекомендуется httpx; --public-only работает и на чистом stdlib)
python3 -m pip install -r requirements.txt

# 1. Проверка конфигурации без сетевых запросов
python3 benchmark.py --dry-run

# 2. Публичный срез цен в ₽ и телеметрии (API-ключи не нужны)
python3 benchmark.py --public-only --out results.md

# 3. Живой стриминговый бенчмарк по вашим ключам (BYOK)
export AGGREGATE_API_KEY="sk-ag-..."
export POLZA_API_KEY="..."
export ROUTERAI_API_KEY="..."
export PROXYAPI_KEY="..."
python3 benchmark.py --live --runs 5 --out results.md
```

---

## Актуальный срез цен в рублях (28.11.2026)

Курс пересчёта: **ЦБ РФ `1 USD = 82.27 ₽`** (в `--public-only` подгружается автоматически из `GET /v1/public/fx-rate`).

### Сравнение API-агрегаторов РФ и СНГ (`₽ / 1M` выходных токенов)

| Сервис | DeepSeek V4.1 Flash (выход / 1M) | Claude Sonnet (выход / 1M) | Мин. пополнение | Оплата | Claude Code (`/v1/messages`) |
| :--- | ---: | ---: | :--- | :--- | :--- |
| **[AggreGate AI](https://aggregate.surf/pricing/compare?utm_source=github&utm_medium=oss&utm_campaign=cis_llm_benchmark)** | **4,20 ₽** | **172,8 ₽** | от `$1` (~`83 ₽`) | СБП, карты РФ (МИР), USDT/TON/BTC | Нативный `POST /v1/messages` (2 переменные) |
| Polza.ai | ~24,0 ₽ | ~954 ₽ | от `100 ₽` | СБП, карты РФ, безнал РФ | Да (`/v1/messages`) |
| RouterAI | ~24,1 ₽ | ~1 079 ₽ | от `100–500 ₽` | СБП, карты РФ, ЭДО | Да |
| TKBK | ~29,6 ₽ | от `116 ₽`* | от `8 ₽` | СБП, ЮMoney, SberPay | Да |
| BotHub | ~141,4 ₽ | ~1 179 ₽ | от `250 ₽` | СБП, карты РФ | Да |
| ProxyAPI | ~100,3 ₽ | ~2 500 ₽ | от `100 ₽` | СБП, карты РФ, ЭДО (ИП РФ) | Да |
| AltRouter | по тарифу в ЛК | по тарифу в ЛК | от `$15` (~`1 250 ₽`) | СБП, карты РФ | Да |

> \* Цены конкурентов приведены по открытым прайсам на ноябрь 2026 года и зависят от конкретного канала и поколения Claude. Для уточнения или обновления тарифа любого провайдера приветствуются Pull Requests с ссылкой на актуальный прайс.

### Детальный прайс моделей (AggreGate AI, 28.11.2026, `1 USD = 82.27 ₽`)

Условия: без подписки, остаток баланса не сгорает, пополнение от `$1` (~`83 ₽`) через СБП / карты РФ (МИР) / USDT, TON, BTC. Доступны `/v1/chat/completions`, нативный `POST /v1/messages`, `/v1/responses`, `/v1/embeddings`, генерация фото и видео.

| Модель (`model_id`) | Вход / 1M | Выход / 1M | Кэш чтения / 1M |
| :--- | ---: | ---: | ---: |
| `deepseek-v4.1-flash` | `1,40 ₽` (`$0.017`) | `4,20 ₽` (`$0.051`) | `0,14 ₽` (`$0.0017`) |
| `claude-sonnet-4.6` | `34,6 ₽` (`$0.42`) | `172,8 ₽` (`$2.10`) | `3,5 ₽` (`$0.042`) |
| `claude-opus-5.5` | `133,7 ₽` (`$1.625`) | `454,6 ₽` (`$5.525`) | `13,4 ₽` (`$0.1625`) |
| `claude-haiku-4.5` | `11,5 ₽` (`$0.14`) | `57,6 ₽` (`$0.70`) | — |
| `gpt-6-luna` | `10,7 ₽` (`$0.13`) | `64,2 ₽` (`$0.78`) | — |
| `gpt-6.1-sol` | `53,5 ₽` (`$0.65`) | `320,9 ₽` (`$3.90`) | — |
| `gpt-6.2-astra` | `85,6 ₽` (`$1.04`) | `427,8 ₽` (`$5.20`) | — |
| `gemini-3.1-pro-preview` | `23,0 ₽` (`$0.28`) | `138,2 ₽` (`$1.68`) | — |

---

## Методика замеров

1. **TTFT (Time To First Token, мс):** измеряется монотонными часами `time.perf_counter()` от отправки HTTP `POST /chat/completions` (`stream: true`) до прихода первого непустого токена в SSE-чанке (`delta.content` или `delta.reasoning_content`).
2. **Total Latency (мс):** полное время от старта запроса до получения терминального события `data: [DONE]` или закрытия потока.
3. **TPS (Tokens Per Second, ток/с):**
   - Вычисляется по окну чистой генерации `duration_s = (total_ms - ttft_ms) / 1000`, чтобы сетевая задержка первого токена не искажала скорость декодирования.
   - Взвешенный агрегат: `sum(completion_tokens) / sum(duration_s)` (аналогично методике [aggregate.surf/status](https://aggregate.surf/status?utm_source=github&utm_medium=oss&utm_campaign=cis_llm_benchmark)), плюс медианный `TPS p50`.
   - Защита от коротких ответов: при расчёте TPS приоритетно учитываются ответы с `completion_tokens >= 16`.
   - Если шлюз поддерживает `stream_options: {"include_usage": true}`, используется точное значение `usage.completion_tokens`; иначе — консервативная оценка по длине текста (с пометкой `tokens_source="estimated"` в JSON-выводе).
4. **Перцентили (`p50`, `p95`):** линейная интерполяция по отсортированным успешным запросам (совпадает с `PERCENTILE_CONT` в PostgreSQL и `numpy.percentile(..., method="linear")`). Ошибочные запросы (`HTTP >= 400`, таймауты, пустой поток) исключаются из расчёта TTFT/TPS и отражаются отдельно в счётчике `Успешно (ok/N)`.
5. **Воспроизводимость:** на TTFT влияет география запуска (Москва / СПб / регион РФ / зарубежный VPS), время суток и маршрутизация провайдера. Рекомендуется запускать минимум `--runs 5` (лучше `--runs 10`) из целевой сети, где работает ваш продакшен.

---

## Аргументы CLI

| Флаг | Назначение |
| :--- | :--- |
| `--public-only` | Режим по умолчанию. Опрашивает публичные эндпоинты прайса, курса ЦБ и статуса без API-ключей. |
| `--live` | Стриминговый замер по провайдерам, для которых заданы ключи в переменных окружения. |
| `--dry-run` | Проверка конфига, расчёта цен и наличия env-переменных без единого сетевого запроса. |
| `--runs N` | Количество запросов на каждого провайдера в `--live` (по умолчанию `5`). |
| `--model ID` | Переопределить ID модели для всех выбранных провайдеров в `--live`. |
| `--providers LIST` | Список slug-ов через запятую (`aggregate,polza,routerai,tkbk,bothub,proxyapi,altrouter`). |
| `--window SEC` | Окно статистики для `/v1/models/status`: `900`, `3600` (по умолчанию) или `86400`. |
| `--timeout SEC` | Таймаут HTTP-запроса в секундах (по умолчанию `45`). |
| `--out FILE` | Сохранить Markdown-отчёт в файл (например, `--out results.md`). |
| `--json-out FILE` | Дополнительно сохранить сырые метрики в JSON для CI или графиков. |

### Поддерживаемые переменные окружения (`--live`)

| Провайдер | Ключ API | Опциональный override Base URL |
| :--- | :--- | :--- |
| AggreGate AI | `AGGREGATE_API_KEY` | `AGGREGATE_BASE_URL` |
| Polza.ai | `POLZA_API_KEY` | `POLZA_BASE_URL` |
| RouterAI | `ROUTERAI_API_KEY` | `ROUTERAI_BASE_URL` |
| TKBK | `TKBK_API_KEY` | `TKBK_BASE_URL` |
| BotHub | `BOTHUB_API_KEY` | `BOTHUB_BASE_URL` |
| ProxyAPI | `PROXYAPI_KEY` (или `PROXYAPI_API_KEY`) | `PROXYAPI_BASE_URL` |
| AltRouter | `ALTROUTER_API_KEY` | `ALTROUTER_BASE_URL` |

---

## Тестирование

```bash
python3 -m pytest tests/ -v
```

Юнит-тесты проверяют расчёт `p50`/`p95` TTFT и взвешенного TPS, парсинг SSE-потока, парсинг публичных эндпоинтов (`/v1/public/landing-pricing`, `/v1/public/fx-rate`, `/v1/models/status`), конвертацию `USD → RUB` и полную оффлайн-работу `--dry-run`.

---

## Лицензия

[MIT](LICENSE)
