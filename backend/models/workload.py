from sqlalchemy import Column, Integer, String, Float, DateTime
from sqlalchemy.orm import relationship
from backend.core.database import Base
from datetime import datetime

class Workload(Base):
    __tablename__ = "workloads"
    
    id = Column(Integer, primary_key=True, index=True)
    dataset_name = Column(String, index=True)
    vector_dimensions = Column(Integer)
    dataset_size = Column(Integer)
    query_rate = Column(Float)  # QPS
    created_at = Column(DateTime, default=datetime.utcnow)
    
    experiments = relationship("Experiment", back_populates="workload")
