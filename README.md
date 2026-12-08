# Smart Waste System

*[English version](README.en.md)*

Інтелектуальна мікросервісна система моніторингу контейнерних майданчиків і логістики вивезення побутових відходів з комп'ютерним зором.
Репозиторій є програмною частиною кваліфікаційної роботи магістра «Моделі та методи комп'ютерного зору в інтелектуальній мікросервісній системі моніторингу та логістики побутових відходів» (ТНТУ, 2026, гілка `diploma`).

## Що робить система

1. **Комп'ютерний зір** (`ai_service`). Детектор YOLOv8n (модель E07, 6 фракцій: пластик, плівка, папір, скло, метал, інше) аналізує кадри камери майданчика. Покадрові рішення агрегуються за правилом «k з N» з відмовою від рішення. Неоднозначні епізоди отримують статус «потрібна перевірка» і передаються диспетчеру.
2. **Центральний сервіс** (`core_service`). Він зберігає майданчики, контейнери, показники датчиків і події в PostgreSQL. Також він приймає показники датчиків з MQTT, віддає REST API і веб-інтерфейс диспетчера.
3. **Цифровий двійник датчиків** (`sensor_emulator`). Модель заповнення контейнерів майданчиків Чернівців з добовим профілем і відмовами датчиків. Показники публікуються в MQTT.
4. **Логістика** (`logistics_service`). Будує маршрути вивезення окремо для кожної фракції як задачу маршрутизації з обмеженням місткості (CVRP). Розв'язувачі: найближчий сусід (базовий), алгоритм заощаджень Кларка – Райта з покращенням 2-opt, OR-Tools.
5. **Сповіщення** (`notification_service`, Node.js). Надсилає повідомлення про події з MQTT у Telegram, якщо задано токен.
6. **Веб-інтерфейс** (`frontend/index.html`). Карта Leaflet + OpenStreetMap з майданчиками, рівнем заповнення, подіями і маршрутами.

```
камера ──► ai_service ──REST──► core_service ◄──MQTT── sensor_emulator
                                   │   ▲                     (цифровий двійник)
                         PostgreSQL│   │REST
                                   ▼   │
                     веб-інтерфейс    logistics_service (CVRP)
                                   │
                         MQTT ──► notification_service ──► Telegram
```

## Стек технологій

Python 3.11, FastAPI, Uvicorn, Pydantic, SQLAlchemy, PostgreSQL 15, paho-mqtt, Eclipse Mosquitto 2, Ultralytics (YOLOv8, RT-DETR), PyTorch, OpenCV, ONNX Runtime, OR-Tools, Node.js 18, HTML/CSS/JavaScript, Leaflet 1.9.4, Docker Compose. Машинне навчання – Google Colab (GPU T4), журнал експериментів – MLflow.

## Структура репозиторію

| Тека | Вміст |
|---|---|
| `ai_service/` | сервіс комп'ютерного зору: `main.py` (API), `aggregation.py` (правило «k з N» з відмовою), `waste_fractions.py` (відображення класів на фракції), `models/` (ваги E07: `best.pt`, `best.onnx`), `tests/` |
| `core_service/` | центральний сервіс: API, моделі даних, підписка на MQTT, роздача веб-інтерфейсу |
| `logistics_service/` | планування маршрутів: `vrp.py` (розв'язувачі), `tests/` |
| `sensor_emulator/` | цифровий двійник датчиків рівня заповнення (`twin.py`, `emulator.py`) |
| `notification_service/` | сповіщення в Telegram |
| `frontend/` | веб-інтерфейс диспетчера |
| `data/sites.json` | майданчики Чернівців (координати з OpenStreetMap) |
| `experiments/` | імітаційний експеримент логістики (`logistics_sim.py`, `plot_logistics.py`) і результати досліджень (`results/`) |
| `notebooks/` | клітинки Google Colab для навчання й оцінювання моделей (див. [notebooks/README.md](notebooks/README.md)) |

## Розгортання

### Вимоги

- Docker 24+ і Docker Compose v2 (Docker Desktop у Windows/macOS);
- близько 6 ГБ вільного місця (образи з PyTorch);
- вільні порти 1883, 5432, 8000, 8002, 8003.

Графічний прискорювач не потрібен: модель E07 працює на центральному процесорі (45–117 мс на кадр у форматі ONNX).

### Запуск

```bash
git clone https://github.com/valyadvorzhak/smart-waste-system.git
cd smart-waste-system
git checkout diploma
docker compose up --build
```

Перший запуск триває 5–15 хвилин, бо Docker збирає образи. Після запуску:

| Адреса | Що там |
|---|---|
| http://localhost:8000/ui/ | веб-інтерфейс диспетчера |
| http://localhost:8000/docs | API центрального сервісу (Swagger) |
| http://localhost:8002/docs | API сервісу комп'ютерного зору |
| http://localhost:8003/docs | API сервісу логістики |

Зупинити: `docker compose down`. Видалити і дані бази: `docker compose down -v`.

### Налаштування (необов'язково)

Змінні задаються у файлі `.env` поруч із `docker-compose.yml`. Не додавайте цей файл у git.

| Змінна | За замовчуванням | Призначення |
|---|---|---|
| `POSTGRES_PASSWORD` | `root` | пароль PostgreSQL (для реального розгортання – змінити) |
| `EMU_SPEED` | `6` | швидкість цифрового двійника: модельних годин за хвилину |
| `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID` | порожні | сповіщення в Telegram; без них сервіс просто не надсилає повідомлень |

Параметри сервісу комп'ютерного зору (змінні середовища `ai-service`):

| Змінна | За замовчуванням | Призначення |
|---|---|---|
| `MODEL_PATH` | `models/best.pt` | ваги детектора (можна `models/best.onnx`) |
| `CONF_MIN` | `0.15` | мінімальна впевненість рамки |
| `TAU`, `TAU_LOW`, `RHO` | `0.5`, `0.25`, `0.5` | параметри правила «k з N»: поріг кадру, поріг присутності, потрібна частка кадрів |

### Перевірка роботи

Детекція на одному фото:

```bash
curl -F "file=@ai_service/test_images/photo_2026-05-22_03-48-41.jpg" http://localhost:8002/detect-photo
```

Аналіз епізоду з подією для майданчика (відео або кілька фото одного предмета):

```bash
curl -F "files=@video.mp4" -F "site_id=S01" -F "every_k=10" http://localhost:8002/analyze-episode
```

Подія з'явиться у веб-інтерфейсі і в `GET http://localhost:8000/api/events`. Побудувати маршрути: кнопка у веб-інтерфейсі або `POST http://localhost:8000/api/routes/plan`.

### Запуск без Docker (для розробки)

Кожен Python-сервіс запускається окремо. Потрібен Python 3.11 і запущені Mosquitto та PostgreSQL. Без змінної `DATABASE_URL` центральний сервіс використовує локальну SQLite (`smartwaste.db`).

```bash
cd core_service && pip install -r requirements.txt && uvicorn main:app --port 8000
cd ai_service && pip install -r requirements.txt && uvicorn main:app --port 8002
cd logistics_service && pip install -r requirements.txt && uvicorn main:app --port 8003
cd sensor_emulator && pip install -r requirements.txt && python emulator.py
```

### Тести

```bash
pip install pytest
cd ai_service && pytest tests
cd logistics_service && pytest tests
```

### Імітаційний експеримент логістики

```bash
cd experiments
python logistics_sim.py --days 28 --seeds 10   # політики вивезення × розв'язувачі на цифровому двійнику
python plot_logistics.py       # графіки
```

## Моделі машинного навчання

Навчання й оцінювання детекторів виконано в Google Colab. Порядок запуску клітинок, вимоги й місця збереження результатів описано в [notebooks/README.md](notebooks/README.md).

Основні результати:

- обрана модель для периферійного вузла без GPU – E07 (YOLOv8n): mAP50 на тесті TACO 0,140, 45–117 мс на кадр на центральному процесорі (ONNX);
- для вузла з GPU – RT-DETR-l (E10): mAP50 0,219, приріст над базовою моделлю +0,075 [0,032; 0,140], близько 80 мс на кадр на NVIDIA T4.

Обмеження й умови застосування кожної моделі наведено в картках моделей у пояснювальній записці (табл. 3.15–3.16).

## Безпека

- Ключі й токени (Roboflow, Telegram) передаються лише через змінні середовища або Colab Secrets і не зберігаються в репозиторії.
- Пароль PostgreSQL за замовчуванням призначений лише для локального запуску.
