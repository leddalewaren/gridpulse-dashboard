from dataclasses import dataclass
from typing import Optional
from datetime import datetime


@dataclass
class FuelMixRecord:
    datetime: datetime
    iso: str
    fuel: str
    fuel_code: str
    mwh: float
    is_renewable: bool


@dataclass
class LoadRecord:
    datetime: datetime
    iso: str
    type: str
    mw: float


@dataclass
class LMPRecord:
    datetime: datetime
    iso: str
    node: str
    lmp: float
    energy: float
    congestion: float
    loss: float


@dataclass
class QueueProject:
    iso: str
    project_name: str
    technology: str
    capacity_mw: float
    state: Optional[str]
    status: str
    queue_date: Optional[datetime]
    study_phase: Optional[str]
