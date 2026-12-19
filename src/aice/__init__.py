"""Active Inference Cognitive Engine (AICE)."""

from aice.agent import ActiveInferenceAgent, PolicyMode
from aice.config import AICEConfig
from aice.engine import AICE
from aice.models.world_model import GenerativeWorldModel

__version__ = "0.1.0"
__all__ = [
    "AICE",
    "AICEConfig",
    "ActiveInferenceAgent",
    "GenerativeWorldModel",
    "PolicyMode",
    "__version__",
]
