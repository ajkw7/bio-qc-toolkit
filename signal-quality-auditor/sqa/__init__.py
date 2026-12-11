"""Signal quality auditor: flag motion artefacts, dropouts and sensor drift in ECG/PPG."""
from .audit import AuditResult, audit, audit_long
from .batch import audit_folder, audit_many, audit_physionet
from .detectors import Config
from .io import PHYSIONET_PRESETS, Recording, load_csv, load_physionet, regularise
from .synth import clean_signal, inject_artefacts, synth_accel

__version__ = "0.2.0"
__all__ = ["audit", "audit_long", "AuditResult", "Config", "audit_many", "audit_folder", "audit_physionet",
           "load_csv", "load_physionet", "regularise", "PHYSIONET_PRESETS", "Recording",
           "clean_signal", "inject_artefacts", "synth_accel", "__version__"]
