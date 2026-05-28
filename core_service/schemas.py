from pydantic import BaseModel

# Описуємо, які дані ми чекаємо від AI-сервісу
class TrashLogCreate(BaseModel):
    bin_id: int        # Номер бака
    trash_type: str    # Тип сміття (пластик, папір тощо)
    confidence: float  # Впевненість нейромережі (наприклад, 0.95)