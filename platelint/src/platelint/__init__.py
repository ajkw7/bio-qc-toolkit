"""platelint: lint microplate layouts, detect positional bias, and correct spatial artefacts."""
from .checks import CheckResult, Thresholds
from .correct import correct_positional
from .geometry import PlateFormat
from .io import canonical_role, merge_layout, read_matrix, read_tidy
from .layout import export_worklist, optimise_layout, optimise_layouts, optimise_strips, parse_counts
from .report import ExperimentReport, PlateReport, validate
from .simulate import Effects, SCENARIOS, simulate_plate

__version__ = "0.2.0"
__all__ = [
    "validate",
    "correct_positional",
    "simulate_plate",
    "Effects",
    "SCENARIOS",
    "optimise_layout",
    "optimise_layouts",
    "optimise_strips",
    "export_worklist",
    "parse_counts",
    "read_tidy",
    "read_matrix",
    "merge_layout",
    "canonical_role",
    "Thresholds",
    "CheckResult",
    "PlateFormat",
    "PlateReport",
    "ExperimentReport",
]
