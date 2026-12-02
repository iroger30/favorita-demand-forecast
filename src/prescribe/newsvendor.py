"""Turn a forecast distribution into an order quantity.

Critical ratio CR = Cu / (Cu + Co), where Cu is the cost of a lost sale and Co the cost
of a surplus unit. The order is the CR quantile of the forecast distribution.

CR is not one number. A perishable family carries a high Co and so a lower order quantile
than a dry staple. Both costs are stated assumptions (Module 1, Table 1 note), not figures
the data supplies, so every result must be reported with a sensitivity range.
"""
from __future__ import annotations
import numpy as np


def critical_ratio(cost_understock: float, cost_overstock: float) -> float:
    if cost_understock <= 0 or cost_overstock <= 0:
        raise ValueError("Both costs must be positive.")
    return cost_understock / (cost_understock + cost_overstock)


def order_quantity(forecast_samples: np.ndarray, cost_understock: float,
                   cost_overstock: float) -> float:
    """Order at the critical-ratio quantile of the predictive distribution."""
    cr = critical_ratio(cost_understock, cost_overstock)
    return float(np.quantile(np.asarray(forecast_samples, dtype=float), cr))
