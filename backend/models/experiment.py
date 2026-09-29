from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship
from backend.core.database import Base
from datetime import datetime

class Experiment(Base):
    __tablename__ = "experiments"
    
    id = Column(Integer, primary_key=True, index=True)
    workload_id = Column(Integer, ForeignKey("workloads.id"))
    index_type = Column(String, index=True)
    parameters = Column(JSON)
    
    latency_p95 = Column(Float)
    recall_at_k = Column(Float)
    memory_usage_mb = Column(Float)
    build_time_s = Column(Float)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    workload = relationship("Workload", back_populates="experiments")
