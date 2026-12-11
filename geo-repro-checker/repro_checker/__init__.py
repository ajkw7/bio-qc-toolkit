"""geo-repro-checker: try to recreate a paper's headline GEO figure and log every ambiguity."""
from .ambiguity import Ambiguity, AmbiguityLog
from .errors import ReproError
from .pipeline import CheckResult, run_check
from .spec import MethodsSpec

__all__ = ["run_check", "CheckResult", "MethodsSpec", "AmbiguityLog", "Ambiguity", "ReproError"]
__version__ = "0.2.0"
