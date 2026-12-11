from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP


def round_score(value, digits: int = 2):
    """Round clinical/reporting scores with decimal half-up semantics."""
    if value is None:
        return None
    try:
        decimal_value = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return value
    if not decimal_value.is_finite():
        return value

    quant = Decimal("1").scaleb(-digits)
    rounded = decimal_value.quantize(quant, rounding=ROUND_HALF_UP)
    if rounded == rounded.to_integral_value():
        return int(rounded)
    return float(rounded)
