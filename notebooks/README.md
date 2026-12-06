# Блокнот Colab (клітинки)

| Файл | Що робить |
|---|---|
| `cell1_setup_train.py` | Google Drive, TACO → 6 фракцій, EDA, драбина E01–E05 з контрольними точками на Drive (ключ Roboflow – зі змінної середовища `ROBOFLOW_API_KEY`) |
| `cell2_data_v2.py` | TrashNet, напівавтоматична розмітка YOLO-World / Оцу, надвибірка, E06–E09 |
| `cell3_eval.py` | одноразова оцінка на тесті, bootstrap-ДІ, парний bootstrap, матриці помилок, аналіз помилок, EigenCAM, ONNX FP32/INT8, експеримент з агрегацією подій |
| `cell4_own_photos.py` | власні фото як зовнішній тест, справжні багаторакурсні епізоди, донавчання E10 з розбиттям за предметами |
| `cell5_events_extra.py` | порівняння правил за однакової повноти, стійкість хибних спрацювань, журнал MLflow |

Результати зберігаються на Google Drive у `Dyplom/` (`experiments.jsonl`, `runs/`, `eval/`, `mlflow/mlflow.db`).
| `cell7_tiling.py` | обробка зображень фрагментами (sliced inference), вибір на валідації |
| `cell8_segmentation.py` | YOLOv8n-seg на масках TACO проти FastSAM / MobileSAM, частка площі засміченості |
| `cell9_size_scope.py` | якість у межах області застосування (середні/великі об’єкти, без фракції «інше») |
