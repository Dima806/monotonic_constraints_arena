"""The arena: fit both ways, measure the tradeoff, compare libraries.

The ``comparison`` module is intentionally not re-exported here: it is run as
``python -m src.evaluation.comparison`` (``make arena``), and importing it from this
package ``__init__`` would double-import it under that entry point. Import its helpers
from ``src.evaluation.comparison`` directly.
"""

from src.evaluation.tradeoff import TradeoffResult, run_tradeoff

__all__ = ["TradeoffResult", "run_tradeoff"]
