"""Response models for the NSIE API (mirror src/pipeline.py output)."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class RecordingInfo(BaseModel):
    recording_id: str
    subject: str
    night: int
    available: bool
    psg_file: Optional[str] = None
    hypnogram_file: Optional[str] = None


class RecordingList(BaseModel):
    recordings: List[RecordingInfo]


class StageInfo(BaseModel):
    label: str
    color: str


class Recording(BaseModel):
    recording_id: str
    subject: str
    night: int
    psg_file: str
    hypnogram_file: str
    recording_start: Optional[str]
    recording_hours: float
    n_epochs_total: int


class AnalysisWindow(BaseModel):
    start_epoch: int
    end_epoch: int
    n_epochs: int
    pad_minutes: float
    start_time: Optional[str]


class Overview(BaseModel):
    metrics: Dict[str, Optional[float]]
    unavailable: Dict[str, str]
    stage_distribution: Dict[str, float]
    summary: str


class Hypnogram(BaseModel):
    epoch_sec: int
    raw: List[int]
    smoothed: List[int]
    smoothing_metrics: Dict[str, Optional[float]]
    transition_matrix: List[List[float]]
    transition_stability: Dict[str, Optional[float]]


class Cycle(BaseModel):
    cycle_id: int
    start_epoch: int
    end_epoch: int
    rem_start_epoch: int
    rem_end_epoch: int
    duration_minutes: float
    rem_minutes: float
    n3_minutes: float


class Cycles(BaseModel):
    cycles: List[Cycle]
    rem_latency_min: Optional[float]
    rem_density: Dict[str, Optional[float]]
    deep_sleep: Dict[str, Optional[float]]


class Insight(BaseModel):
    pattern: str
    confidence: float
    text: str
    evidence: List[str]
    supporting_metrics: Dict[str, Optional[float]]
    interpretation: str
    caveats: List[str]


class Anomaly(BaseModel):
    anomaly: str
    text: str
    clinical_interpretation: str
    transition_value: Optional[float] = None
    count: Optional[int] = None
    from_stage: Optional[int] = None
    to_stage: Optional[int] = None
    z_score: Optional[float] = None
    population_mean: Optional[float] = None


class Report(BaseModel):
    summary: str
    insights: List[Insight]
    transition_anomalies: List[Anomaly]
    high_confidence_patterns: List[str]
    confidence_overall: float
    rules_evaluated: List[str]


class Analysis(BaseModel):
    pipeline_version: str
    config: Dict[str, Any]
    disclaimer: str
    stages: Dict[str, StageInfo]
    recording: Recording
    analysis_window: AnalysisWindow
    overview: Overview
    hypnogram: Hypnogram
    cycles: Cycles
    report: Report
