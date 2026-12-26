"""Active Inference Cognitive Engine (AICE)."""

from aice.categorical import (
    COMPUTATIONAL_PHENOTYPES,
    COMPUTATIONAL_PHENOTYPE_IDS,
    CategoricalAgent,
    CategoricalModel,
    ComputationalPhenotype,
    create_phenotype,
    get_phenotype,
    list_phenotypes,
    load_model,
    dump_model,
    tmaze_model,
    orbital_model,
)

__version__ = "0.2.0"

_LEARNED = {
    "AICE",
    "AICEConfig",
    "ActiveInferenceAgent",
    "GenerativeWorldModel",
    "PolicyMode",
}

__all__ = [
    "AICE",
    "AICEConfig",
    "ActiveInferenceAgent",
    "COMPUTATIONAL_PHENOTYPES",
    "COMPUTATIONAL_PHENOTYPE_IDS",
    "CategoricalAgent",
    "CategoricalModel",
    "ComputationalPhenotype",
    "create_phenotype",
    "get_phenotype",
    "list_phenotypes",
    "GenerativeWorldModel",
    "PolicyMode",
    "dump_model",
    "load_model",
    "orbital_model",
    "tmaze_model",
    "__version__",
]


def __getattr__(name: str):
    if name in _LEARNED:
        try:
            from aice.agent import ActiveInferenceAgent, PolicyMode
            from aice.config import AICEConfig
            from aice.engine import AICE
            from aice.models.world_model import GenerativeWorldModel
        except ImportError as exc:  # pragma: no cover - depends on optional torch
            raise ImportError(
                "The learned world-model path needs PyTorch. "
                "Install torch and `pip install -e '.[torch]'`, "
                "or use CategoricalAgent with a JSON model."
            ) from exc
        mapping = {
            "AICE": AICE,
            "AICEConfig": AICEConfig,
            "ActiveInferenceAgent": ActiveInferenceAgent,
            "GenerativeWorldModel": GenerativeWorldModel,
            "PolicyMode": PolicyMode,
        }
        globals().update(mapping)
        return mapping[name]
    raise AttributeError(f"module 'aice' has no attribute {name!r}")
