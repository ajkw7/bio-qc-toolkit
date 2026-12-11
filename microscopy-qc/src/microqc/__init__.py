"""microqc: image quality control for microscopy experiments."""

__version__ = "0.4.0"

from .pipeline import run_qc  # noqa: E402
from .scoring import (  # noqa: E402
    ScoringConfig,
    fit_reference,
    load_reference,
    save_reference,
    score_table,
)

__all__ = [
    "run_qc",
    "score_table",
    "ScoringConfig",
    "fit_reference",
    "save_reference",
    "load_reference",
    "__version__",
]
