import numpy as np

from rockclass.aggregate import aggregate_predictions


def test_section_vote_uses_mean_log_probability():
    # section A: two weakly wrong patches and one strongly right patch -> right overall
    p = np.array([[0.4, 0.6, 0.0], [0.4, 0.6, 0.0], [0.98, 0.01, 0.01]]) + 1e-6
    out = aggregate_predictions(np.log(p), labels=[0, 0, 0], keys=["A", "A", "A"])
    assert out.loc["A", "pred"] == 0 and out.loc["A", "label"] == 0
