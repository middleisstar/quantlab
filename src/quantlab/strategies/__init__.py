# src/quantlab/strategies/__init__.py
# Import submodules so that @register_strategy decorators execute on package import.

from .xs_momentum import XSMomentumTopN            # noqa: F401
from .sma_cross import SMACrossEqualWeight         # noqa: F401
from .allocation_plan import AllocationPlanStrategy # noqa: F401
from .external_signal import ExternalSignalWeights  # noqa: F401