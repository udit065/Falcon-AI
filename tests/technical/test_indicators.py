import json
from pathlib import Path

import numpy as np
import pytest

from falcon.technical import indicators as ta

REF = json.loads((Path(__file__).parent / "talib_reference.json").read_text())
H, L, C = (np.array(REF[k]) for k in ("high", "low", "close"))


def compute(h, low, c):
    adx, plus, minus = ta.adx(h, low, c)
    line, trigger, histogram = ta.macd(c)
    lower, middle, upper = ta.bollinger(c)
    k, d = ta.stoch_rsi(c)
    return {
        **{f"ema{n}": ta.ema(c, n) for n in (9, 20, 50, 200)},
        "rsi": ta.rsi(c), "atr": ta.atr(h, low, c), "adx": adx, "plus_di": plus,
        "minus_di": minus, "macd": line, "macd_signal": trigger, "macd_histogram": histogram,
        "roc": ta.roc(c), "cci": ta.cci(h, low, c), "bollinger_lower": lower,
        "bollinger_middle": middle, "bollinger_upper": upper, "stoch_rsi_k": k, "stoch_rsi_d": d,
    }  # fmt: skip


@pytest.mark.parametrize("name", sorted(REF["values"]))
def test_matches_talib(name):
    ours = compute(H, L, C)[name]
    assert ours[REF["at"]] == pytest.approx(REF["values"][name], abs=1e-4)
    if name != "macd":  # TA-Lib hides the MACD line until its signal line exists.
        assert np.flatnonzero(~np.isnan(ours))[0] == REF["first"][name]


def test_later_bars_never_change_earlier_values():
    full = compute(H, L, C) | {"supertrend": ta.supertrend(H, L, C)[0]}
    for cut in (60, 217, 333):
        part = compute(H[:cut], L[:cut], C[:cut])
        part["supertrend"] = ta.supertrend(H[:cut], L[:cut], C[:cut])[0]
        for name, values in part.items():
            np.testing.assert_array_equal(values, full[name][:cut], err_msg=name)


def test_supertrend_by_hand():
    # ATR over one bar with multiplier 1, so the band is simply middle +- true range.
    high = np.array([10.0, 11, 12, 13, 10, 9])
    low = np.array([9.0, 10, 11, 12, 8, 7])
    close = np.array([9.5, 11, 12, 13, 8, 7])
    line, direction = ta.supertrend(high, low, close, 1, 1)
    # True ranges: -, 1.5, 1, 1, 5, 2. Lower bands: 9, 10.5, 11.5, then the close of 8
    # breaks 11.5, so the side flips to the upper band 9 + 5 = 14, then 8 + 2 = 10.
    assert np.isnan(line[0])
    assert line[1:].tolist() == [9, 10.5, 11.5, 14, 10]
    assert direction[1:].tolist() == [1, 1, 1, -1, -1]


def test_vwap_and_volatility_by_hand():
    x = np.array([10.0, 20, 30])
    assert ta.vwap(x, x, x, np.array([1.0, 1, 2])).tolist() == [10, 15, 22.5]
    assert np.isnan(ta.vwap(x, x, x, np.zeros(3))).all()
    c = np.exp(np.cumsum([0, 0.01, -0.01, 0.01, -0.01]))
    expected = np.std([0.01, -0.01, 0.01, -0.01], ddof=1) * 252**0.5
    assert ta.historical_volatility(c, 4)[-1] == pytest.approx(expected)


def test_flat_and_short_series_are_safe():
    flat = np.full(80, 100.0)
    values = compute(flat, flat, flat)
    assert values["rsi"][-1] == 50 and values["cci"][-1] == 0 and values["adx"][-1] == 0
    for x in compute(flat[:5], flat[:5], flat[:5]).values():
        assert np.isnan(x).all()
