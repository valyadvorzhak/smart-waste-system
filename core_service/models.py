from datetime import datetime

from sqlalchemy import JSON, Boolean, Column, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from database import Base


class Site(Base):
    """Container site (контейнерний майданчик) with an optional camera."""
    __tablename__ = "sites"
    id = Column(String, primary_key=True)
    name = Column(String)
    lat = Column(Float)
    lon = Column(Float)
    camera = Column(Boolean, default=True)
    containers = relationship("Container", back_populates="site")
    events = relationship("Event", back_populates="site")


class Container(Base):
    __tablename__ = "containers"
    id = Column(String, primary_key=True)
    site_id = Column(String, ForeignKey("sites.id"))
    fraction = Column(String, index=True)
    volume_m3 = Column(Float, default=1.1)
    fill_level = Column(Float, default=0.0)        # last sensor reading 0..1
    fill_rate = Column(Float, default=0.0)         # estimated share per hour
    updated_at = Column(DateTime, default=datetime.utcnow)
    site = relationship("Site", back_populates="containers")


class FillHistory(Base):
    __tablename__ = "fill_history"
    id = Column(Integer, primary_key=True)
    container_id = Column(String, ForeignKey("containers.id"), index=True)
    fill_level = Column(Float)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)


class Event(Base):
    """CV event produced by temporal aggregation over an episode (not a single frame)."""
    __tablename__ = "events"
    id = Column(Integer, primary_key=True)
    site_id = Column(String, ForeignKey("sites.id"), index=True)
    type = Column(String)          # contamination | litter | overflow | uncertain
    fraction = Column(String, nullable=True)
    confidence = Column(Float)
    support = Column(Float)        # a_f – share of frames supporting the decision
    n_frames = Column(Integer)
    details = Column(JSON, default=dict)
    status = Column(String, default="new")  # new | confirmed | rejected | resolved
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    site = relationship("Site", back_populates="events")


class RoutePlan(Base):
    __tablename__ = "route_plans"
    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    solver = Column(String)
    total_km = Column(Float)
    plan = Column(JSON)
