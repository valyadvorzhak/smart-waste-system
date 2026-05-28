from fastapi import FastAPI, Depends
from sqlalchemy.orm import Session
import models, schemas, mqtt
from database import engine, get_db

# Автоматично створюємо всі таблиці в базі
models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="Smart Waste Core API")

# Підключаємося до MQTT при старті
mqtt.connect_mqtt()


@app.get("/")
def read_root():
    return {"message": "Core Service працює і підключений до PostgreSQL!"}


@app.get("/cities/")
def get_cities(db: Session = Depends(get_db)):
    cities = db.query(models.City).all()
    return cities


@app.post("/log-trash/")
def log_trash(log: schemas.TrashLogCreate, db: Session = Depends(get_db)):
    # 1. Створюємо запис для бази даних
    db_log = models.TrashLog(
        bin_id=log.bin_id,
        trash_type=log.trash_type,
        confidence=log.confidence
    )
    # 2. Зберігаємо в базу
    db.add(db_log)
    db.commit()
    db.refresh(db_log)

    # 3. ВІДПРАВЛЯЄМО ПОВІДОМЛЕННЯ ЧЕРЕЗ MQTT
    # (Для тесту відправляємо сигнал кожного разу, коли падає сміття)
    mqtt.send_alert(bin_id=log.bin_id, trash_type=log.trash_type)

    return {"message": "Сміття записано, сигнал відправлено!", "log_id": db_log.id}