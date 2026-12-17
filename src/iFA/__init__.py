"""iFA: informed factor analysis with covariate-informed latent factors."""

from .build_model import FAModel
from .FA_model import FA

__all__ = ["FAModel", "FA"]
__version__ = "0.1.0"
