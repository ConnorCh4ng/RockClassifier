"""Combine patch predictions into image- and section-level predictions."""
import numpy as np
import pandas as pd


def aggregate_logprobs(logp, keys):
    """Average log-probabilities of all patches sharing a key (image or section).

    Averaging log-probabilities = multiplying patch likelihoods (geometric mean), i.e. treating
    patches as independent pieces of evidence. Returns a DataFrame indexed by key.
    """
    df = pd.DataFrame(np.asarray(logp))
    df["key"] = np.asarray(keys)
    return df.groupby("key").mean()


def aggregate_predictions(logp, labels, keys):
    """Per-key mean log-probabilities, predicted class and true label."""
    agg = aggregate_logprobs(logp, keys)
    truth = pd.Series(np.asarray(labels), index=np.asarray(keys)).groupby(level=0).first()
    out = agg.copy()
    out["pred"] = agg.to_numpy().argmax(axis=1)
    out["label"] = truth.loc[agg.index].to_numpy()
    return out
