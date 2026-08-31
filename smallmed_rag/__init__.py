"""
smallmed_rag — reusable pipeline for the study
"Does Retrieval Actually Help Small Medical LLMs? A Cross-Family and
Position-Sensitivity Study below 8B".

The heavy logic lives in this importable package (versioned, unit-testable);
the notebooks in ~/notebooks/FinalProjectInitial import it and are the
browser-visible artifacts. This keeps notebooks readable and results
reproducible from a single source of truth (config.py).
"""
from . import config
from . import reproducibility

__all__ = ["config", "reproducibility"]
__version__ = "0.1.0"
