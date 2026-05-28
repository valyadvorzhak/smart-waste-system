from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

# Наші дані з docker-compose (користувач waste_admin, пароль super_secret_password)
SQLALCHEMY_DATABASE_URL = "postgresql://postgres:root@localhost:5432/smartwaste_db"

engine = create_engine(SQLALCHEMY_DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()