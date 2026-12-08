# Smart Waste System

*[Українська версія](README.md)*

An intelligent microservice system that monitors container sites and plans the collection of household waste, using computer vision.
This repository is the software part of the master's thesis "Computer vision models and methods in an intelligent microservice system for monitoring and logistics of household waste" (Ternopil Ivan Puluj National Technical University, 2026, branch `diploma`).

## What the system does

1. **Computer vision** (`ai_service`). A YOLOv8n detector (model E07, 6 fractions: plastic, film, paper, glass, metal, other) analyses frames from a site camera. Per-frame decisions are aggregated with a "k of N" rule with abstention. Ambiguous episodes get the status "needs review" and are passed to the dispatcher.
2. **Core service** (`core_service`). Stores sites, containers, sensor readings and events in PostgreSQL. It also receives sensor readings over MQTT and serves the REST API and the dispatcher web interface.
3. **Sensor digital twin** (`sensor_emulator`). A fill-level model of the container sites of Chernivtsi (Ukraine), with a daily profile and sensor failures. Readings are published over MQTT.
4. **Logistics** (`logistics_service`). Plans collection routes separately for every fraction as a capacitated vehicle routing problem (CVRP). Solvers: nearest neighbour (baseline), Clarke–Wright savings with 2-opt improvement, and OR-Tools.
5. **Notifications** (`notification_service`, Node.js). Forwards MQTT events to Telegram when a bot token is set.
6. **Web interface** (`frontend/index.html`). A Leaflet + OpenStreetMap map with sites, fill levels, events and routes.

```
camera ──► ai_service ──REST──► core_service ◄──MQTT── sensor_emulator
                                   │   ▲                    (digital twin)
                         PostgreSQL│   │REST
                                   ▼   │
                     web interface    logistics_service (CVRP)
                                   │
                         MQTT ──► notification_service ──► Telegram
```

## Technology stack

- **Backend:** Python 3.11, FastAPI, Uvicorn, Pydantic, SQLAlchemy, PostgreSQL 15.
- **Messaging:** paho-mqtt, Eclipse Mosquitto 2.
- **Computer vision:** Ultralytics (YOLOv8, RT-DETR), PyTorch, OpenCV, ONNX Runtime.
- **Routing:** OR-Tools.
- **Frontend and notifications:** Node.js 18, HTML/CSS/JavaScript, Leaflet 1.9.4.
- **Deployment:** Docker Compose.
- **Machine learning:** Google Colab (T4 GPU), with MLflow as the experiment log.

## Repository layout

| Folder | Contents |
|---|---|
| `ai_service/` | computer vision service: `main.py` (API), `aggregation.py` ("k of N" rule with abstention), `waste_fractions.py` (class-to-fraction mapping), `models/` (E07 weights: `best.pt`, `best.onnx`), `tests/` |
| `core_service/` | core service: API, data model, MQTT subscription, serves the web interface |
| `logistics_service/` | route planning: `vrp.py` (solvers), `tests/` |
| `sensor_emulator/` | digital twin of fill-level sensors (`twin.py`, `emulator.py`) |
| `notification_service/` | Telegram notifications |
| `frontend/` | dispatcher web interface |
| `data/sites.json` | container sites of Chernivtsi (coordinates from OpenStreetMap) |
| `experiments/` | logistics simulation (`logistics_sim.py`, `plot_logistics.py`) and study results (`results/`) |
| `notebooks/` | Google Colab cells for training and evaluating the models (guide below; Ukrainian version in [notebooks/README.md](notebooks/README.md)) |

## Deployment

### Requirements

- Docker 24+ with Docker Compose v2 (Docker Desktop on Windows/macOS);
- about 6 GB of free disk space (images include PyTorch);
- free ports 1883, 5432, 8000, 8002, 8003.

No GPU is needed: model E07 runs on the CPU (45–117 ms per frame in ONNX format).

### Run

```bash
git clone https://github.com/valyadvorzhak/smart-waste-system.git
cd smart-waste-system
git checkout diploma
docker compose up --build
```

The first start takes 5–15 minutes while Docker builds the images. Then open:

| URL | What is there |
|---|---|
| http://localhost:8000/ui/ | dispatcher web interface |
| http://localhost:8000/docs | core service API (Swagger) |
| http://localhost:8002/docs | computer vision service API |
| http://localhost:8003/docs | logistics service API |

To stop the system, run `docker compose down`. To also delete the database volume, run `docker compose down -v`.

### Configuration (optional)

Set variables in a `.env` file next to `docker-compose.yml`. Do not commit that file.

| Variable | Default | Purpose |
|---|---|---|
| `POSTGRES_PASSWORD` | `root` | PostgreSQL password (change it for any real deployment) |
| `EMU_SPEED` | `6` | digital twin speed: simulated hours per real minute |
| `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID` | empty | Telegram notifications; without them nothing is sent |

Computer vision service settings (environment of `ai-service`):

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_PATH` | `models/best.pt` | detector weights (`models/best.onnx` also works) |
| `CONF_MIN` | `0.15` | minimum box confidence |
| `TAU`, `TAU_LOW`, `RHO` | `0.5`, `0.25`, `0.5` | "k of N" rule: frame threshold, presence threshold, required share of frames |

### Smoke test

Detection on one photo:

```bash
curl -F "file=@ai_service/test_images/photo_2026-05-22_03-48-41.jpg" http://localhost:8002/detect-photo
```

Episode analysis that sends an event for a site (a video, or several photos of one item):

```bash
curl -F "files=@video.mp4" -F "site_id=S01" -F "every_k=10" http://localhost:8002/analyze-episode
```

The event appears in the web interface and at `GET http://localhost:8000/api/events`. Routes can be planned with the button in the web interface or with `POST http://localhost:8000/api/routes/plan`.

### Running without Docker (development)

Each Python service starts separately. You need Python 3.11 with Mosquitto and PostgreSQL running. Without `DATABASE_URL` the core service falls back to a local SQLite file (`smartwaste.db`).

```bash
cd core_service && pip install -r requirements.txt && uvicorn main:app --port 8000
cd ai_service && pip install -r requirements.txt && uvicorn main:app --port 8002
cd logistics_service && pip install -r requirements.txt && uvicorn main:app --port 8003
cd sensor_emulator && pip install -r requirements.txt && python emulator.py
```

### Tests

```bash
pip install pytest
cd ai_service && pytest tests
cd logistics_service && pytest tests
```

### Logistics simulation

```bash
cd experiments
python logistics_sim.py --days 28 --seeds 10   # collection policies × solvers on the digital twin
python plot_logistics.py                       # plots
```

## Machine learning notebooks

All computer vision experiments were run in Google Colab. Every `notebooks/cell*.py` file is one notebook cell, and later cells use results that earlier cells saved to Google Drive.

### Setup

1. **Google Drive.** Create two folders in "My Drive":
   - `Dyplom/` – cells write weights, logs and results here;
   - `Dyplom_photos/` – your own photos and videos (only cells 4, 14 and 15 need them).
2. **Code.** Copy the `cell*.py` files into `Dyplom/`.
3. **Runtime.** In Colab choose Runtime → Change runtime type → T4 GPU.
4. **Roboflow key** (needed by cell 1 to download TACO). Store it in Colab Secrets as `ROBOFLOW_API_KEY`, then run this before cell 1:
   ```python
   import os; from google.colab import userdata
   os.environ['ROBOFLOW_API_KEY'] = userdata.get('ROBOFLOW_API_KEY')
   ```
   Never put the key into code or into the repository.

### How to run

- **Cell 1.** Paste it into Colab in full, because it contains a `!pip install` line that `exec` cannot run. Run it first in **every** new session. It mounts Drive, installs packages and prepares TACO in `/content/data_v1`. It skips training for any model whose `Dyplom/runs/<ID>/weights/best.pt` already exists.
- **Other cells.** Run them from their file on Drive. The waiting loop covers the delay with which Drive mounts after a restart:
  ```python
  import os, time; P = '/content/drive/MyDrive/Dyplom/cell14_own_data.py'
  _ = [time.sleep(5) for _ in range(60) if not (os.listdir('/content/drive/MyDrive/Dyplom') and os.path.exists(P))]
  exec(open(P, encoding='utf-8').read())
  ```
- **Outputs.** Each cell prints `=== TAG === {json}` lines and saves its results to Drive.
- **Interruptions.** Interrupted training resumes from `last.pt`: run cell 1 again, then the same cell.
- **Out of memory.** If the session crashes because RAM ran out, use Runtime → Restart session, then run cell 1, then the cell you need.

### Cells, order and dependencies

The run times in this table are rough estimates.

| # | File | What it does | Needs | Time on T4 (approx.) |
|---|---|---|---|---|
| 1 | `cell1_setup_train.py` | Drive, TACO → 6 fractions (data v1), EDA, MLflow, ladder E01–E05 | Roboflow key | 3–5 h (first run) |
| 2 | `cell2_data_v2.py` | TACO + TrashNet with semi-automatic labelling (YOLO-World / Otsu), oversampling (data v2), E06–E09 | 1 | 3–4 h |
| 3 | `cell3_eval.py` | single test evaluation, bootstrap CIs, paired bootstrap, confusion matrices, error analysis, EigenCAM, ONNX FP32/INT8, event aggregation; writes `eval/events_test.json` | 1, 2 | 30–40 min |
| 5 | `cell5_events_extra.py` | event rules compared at matched recall, robustness of false alarms | 3 | 10 min |
| 7 | `cell7_tiling.py` | sliced (tiled) inference | 3 | 20 min |
| 8 | `cell8_segmentation.py` | YOLOv8n-seg (S01) on TACO masks vs FastSAM / MobileSAM | 1 | 1 h |
| 9 | `cell9_size_scope.py` | quality within the operating domain (medium and large objects) | 3 | 10 min |
| 10 | `cell10_two_stage.py` | study 2: two-stage pipeline, waste detector (S2B) + fraction classifier (S2C) | 1, 2 | 1.5 h |
| 11 | `cell11_sorting_cls.py` | study 3: sorting-station classifier S3A on TrashNet | 2 | 30 min |
| 12 | `cell12_yoloworld.py` | study 4: zero-shot YOLO-World vs E07 | 3 | 20 min |
| 13 | `cell13_rtdetr.py` | study 5: RT-DETR-l (E10) fine-tuned on data v1, compared with E03/E07, CPU latency | 1, 3 | 1.5 h |
| 14 | `cell14_own_data.py` | own photos and videos as an independent external test (E01, E07, E10, S3A); E10 vs E01 criterion; GPU latency | 1, 3, 11, 13 + photos | 30–40 min |
| 15 | `cell15_gallery.py` | gallery of recognition examples for the thesis appendix (a curated selection, not a metric) | 1, 8, 13 + photos | 15 min |
| 4 | `cell4_own_photos.py` | early version of the own-photo test with fine-tuning (`OWN_FT`); superseded by cell 14 and not used in the thesis | 3 + photos | – |

There is no cell 6. Model IDs:
- E01–E10 – ladder steps;
- S01 – segmentation;
- S2A–S2D – two-stage pipeline;
- S3A – sorting-station classifier.

All ladder steps use the same training hyperparameters: Ultralytics defaults, `seed=0`, early stopping after 20 epochs without improvement.

### Own photos and videos (cells 14, 15)

```
Dyplom_photos/
  plastic/01/*.jpg  plastic/02/*.jpg ...   # one folder = one item, several viewpoints
  film/  paper/  glass/  metal/  other/
  half/01/*.jpg ...                        # half-filled mesh containers (illustration only)
  VID_*.mp4                                # short videos; labels are set in cells 14 and 15 (LAB dict)
```

The photos are never used for training. Confidence intervals come from a bootstrap over **items**, because photos of one item are not independent.

### Where results go

| Path on Drive | Contents |
|---|---|
| `Dyplom/runs/<ID>/` | weights (`weights/best.pt`, `last.pt`), training curves, `args.yaml` with hyperparameters |
| `Dyplom/experiments.jsonl` | one line per ladder run |
| `Dyplom/mlflow/mlflow.db` | MLflow log (`mlflow ui --backend-store-uri sqlite:///mlflow.db`) |
| `Dyplom/eval/` | evaluation results: `events_test.json`, `own_test/own_test.json`, `gallery/*.jpg`, `gallery/gallery.json`, etc. |

Copies of the final JSON files used in the thesis are in `experiments/results/`.

## Main results

| Study | Criterion | Result | Met |
|---|---|---|---|
| 1: ladder E01–E09 (YOLO) | test mAP50 − E01 ≥ 0.05 and lower CI bound > 0 | best on validation is E07: 0.140 vs 0.140 | no |
| 2: two-stage pipeline (YOLOv8s "waste" + YOLOv8n-cls) | same | 0.180 vs 0.140; difference 0.040, CI [0.003; 0.088] | no (significant but below threshold) |
| 3: fraction classification, TrashNet | accuracy ≥ 0.85 | 0.953, CI [0.932; 0.971] | yes |
| 3: fraction classification, own photos | accuracy ≥ 0.70 | 0.29, CI [0.18; 0.42] (450 photos, 52 items) | no |
| 4: zero-shot YOLO-World (YOLOv8l-worldv2) | compared with E07 in one run | 0.219 vs 0.127; difference +0.092, CI [−0.017; 0.182], not significant; CPU 1369 ms vs 179 ms | – |
| 5: RT-DETR-l (E10) | same as study 1 | 0.219 vs 0.144 (same run); difference +0.075, CI [0.032; 0.140]; CPU 1169 ms, T4 GPU 80–83 ms | yes for accuracy; misses the 200 ms CPU limit |

The deployment recommendations that follow from these results:
- **CPU-only edge node:** E07 (YOLOv8n), 45–117 ms per frame in ONNX.
- **Node with a GPU:** RT-DETR-l (E10), about 80 ms per frame on a T4.

The limits and conditions of use for each model are given in the model cards of the thesis (tables 3.15–3.16).

## Security

- Keys and tokens (Roboflow, Telegram) are passed only through environment variables or Colab Secrets and are never stored in the repository.
- The default PostgreSQL password is meant for local runs only.
