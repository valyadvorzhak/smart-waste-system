from sqlalchemy import Column, Integer, String, Float, ForeignKey, DateTime
from sqlalchemy.orm import relationship
from datetime import datetime
from database import Base


class City(Base):
    __tablename__ = "cities"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, index=True)
    districts = relationship("District", back_populates="city")


class District(Base):
    __tablename__ = "districts"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True)
    city_id = Column(Integer, ForeignKey("cities.id"))

    city = relationship("City", back_populates="districts")
    bins = relationship("Bin", back_populates="district")


class Bin(Base):
    __tablename__ = "bins"

    id = Column(Integer, primary_key=True, index=True)
    address = Column(String)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    district_id = Column(Integer, ForeignKey("districts.id"))

    district = relationship("District", back_populates="bins")
    fill_history = relationship("FillHistory", back_populates="bin")
    trash_logs = relationship("TrashLog", back_populates="bin")


class FillHistory(Base):
    __tablename__ = "fill_history"

    id = Column(Integer, primary_key=True, index=True)
    bin_id = Column(Integer, ForeignKey("bins.id"))
    fill_level = Column(Integer)
    timestamp = Column(DateTime, default=datetime.utcnow)

    bin = relationship("Bin", back_populates="fill_history")


class TrashLog(Base):
    __tablename__ = "trash_logs"

    id = Column(Integer, primary_key=True, index=True)
    bin_id = Column(Integer, ForeignKey("bins.id"))
    trash_type = Column(String)
    confidence = Column(Float)
    timestamp = Column(DateTime, default=datetime.utcnow)

    bin = relationship("Bin", back_populates="trash_logs")