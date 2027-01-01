import pandas as pd
import pytest
from rockclass.data.exclusions import exclude


def test_first_reason_wins_and_input_is_unchanged():
    df = pd.DataFrame({"ok": [True, False, False], "dup": [True, True, False]})
    out = exclude(exclude(df, ~df.ok, "unreadable"), df.dup, "duplicate")
    assert out.exclude_reason.tolist() == ["duplicate", "unreadable", "unreadable"]
    assert "exclude_reason" not in df


def test_empty_reason_is_rejected():
    with pytest.raises(ValueError):
        exclude(pd.DataFrame({"ok": [True]}), [True], "")
