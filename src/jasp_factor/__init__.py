"""NEO JASP Python Factor module (`jaspFactorNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .confirmatory_factor_analysis import (
    ConfirmatoryFactorAnalysisOptions,
    confirmatoryFactorAnalysis,
)
from .exploratory_factor_analysis import (
    ExploratoryFactorAnalysisOptions,
    exploratoryFactorAnalysis,
)
from .latent_class_analysis import (
    LatentClassAnalysisOptions,
    latentClassAnalysis,
)
from .number_of_factors import NumberOfFactorsOptions, numberOfFactors
from .principal_component_analysis import (
    PrincipalComponentAnalysisOptions,
    principalComponentAnalysis,
)

_UI_DIR = Path(str(files("jasp_factor") / "jaspFactorNeo"))

MODULE = jasp.JaspModule(
    name="jaspFactorNeo",
    version="0.1.0",
    analyses={
        "numberOfFactors": numberOfFactors,
        "principalComponentAnalysis": principalComponentAnalysis,
        "exploratoryFactorAnalysis": exploratoryFactorAnalysis,
        "confirmatoryFactorAnalysis": confirmatoryFactorAnalysis,
        "latentClassAnalysis": latentClassAnalysis,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "ConfirmatoryFactorAnalysisOptions",
    "ExploratoryFactorAnalysisOptions",
    "LatentClassAnalysisOptions",
    "MODULE",
    "NumberOfFactorsOptions",
    "PrincipalComponentAnalysisOptions",
    "confirmatoryFactorAnalysis",
    "exploratoryFactorAnalysis",
    "latentClassAnalysis",
    "numberOfFactors",
    "principalComponentAnalysis",
]
