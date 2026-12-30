import base64
import json
from datetime import datetime, timedelta

import pytest

from falcon.core.clock import IST
from falcon.data.token import token_end, token_warning

END = datetime(2026, 12, 31, 3, 30, tzinfo=IST)


def made(**content):
    part = base64.urlsafe_b64encode(json.dumps(content).encode()).decode().rstrip("=")
    return f"eyJhbGciOiJIUzI1NiJ9.{part}.signature"


def test_the_end_is_read_from_the_token():
    for padding in ("", "x", "xx", "xxx"):  # Every length that the encoding can have.
        assert token_end(made(sub=padding, exp=int(END.timestamp()))) == END


@pytest.mark.parametrize(
    "token",
    [None, "", "x", "a.b.c", "a.é.c", made(sub="x"), made(exp="soon"), made(exp=None),
     made(exp=1e30), "a.MTI.c"],
)  # fmt: skip
def test_a_token_that_does_not_say_gives_no_warning(token):
    assert token_end(token) is None and token_warning(token, END) is None


def test_the_warning_starts_a_day_before():
    token = made(exp=int(END.timestamp()))
    assert token_warning(token, END - timedelta(days=1, seconds=1)) is None
    ended, text = token_warning(token, END - timedelta(days=1))
    assert not ended and "ends at 03:30 on 31 Dec 2026" in text
    ended, text = token_warning(token, END)
    assert ended and "ended at 03:30 on 31 Dec 2026" in text
    assert "Analytics tab" in text and ".env" in text
    assert not any(part in text for part in token.split("."))
