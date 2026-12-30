"""Validated batch core shared by `BasanosEngine` and `BasanosStream`.

`BatchCore` holds the three engine inputs (``prices``, ``mu``, ``cfg``),
validates them on construction, and composes `CoreDataMixin` (``assets``,
``ret_adj``, ``vola``, ``cor``) and `SolveMixin` (the per-timestamp solve and
``warmup_state``).

It also composes `SignalEvaluatorMixin`. The stream never calls the IC
methods, but the solve mixin's methods are typed ``self: EngineProtocol``
(enforced by ``tests/test_math/test_engine_protocol.py``), and that protocol
includes ``_ic_series``. The IC mixin is stateless, so carrying it costs nothing
and keeps the single-protocol convention intact.

`BasanosEngine` subclasses it and adds the diagnostics and performance
mixins. `BasanosStream.from_warmup` builds a `BatchCore`
directly, so the streaming path runs the same validation and solve code as the
batch engine without depending on the ``optimizer`` facade.
"""

import dataclasses

import polars as pl

from ._config import BasanosConfig
from ._engine_core import CoreDataMixin
from ._engine_ic import SignalEvaluatorMixin
from ._engine_solve import SolveMixin
from ._engine_validation import validate_inputs


@dataclasses.dataclass(frozen=True)
class BatchCore(CoreDataMixin, SolveMixin, SignalEvaluatorMixin):
    """Validated ``prices`` / ``mu`` / ``cfg`` with core data access and solve logic.

    Attributes:
        prices: Polars DataFrame of price levels per asset over time.
        mu: Polars DataFrame of expected-return signals aligned with *prices*.
        cfg: Immutable `BasanosConfig`.
    """

    prices: pl.DataFrame
    mu: pl.DataFrame
    cfg: BasanosConfig

    def __post_init__(self) -> None:
        """Validate inputs by delegating to `validate_inputs`."""
        validate_inputs(self.prices, self.mu, self.cfg)
