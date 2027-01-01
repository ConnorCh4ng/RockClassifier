def exclude(df, mask, reason):
    """Return a copy of df with exclude_reason set where mask is true.

    Each image keeps only its first reason; images still in use have "".
    """
    if not reason:
        raise ValueError("reason must not be empty")
    df = df.copy()
    if "exclude_reason" not in df:
        df["exclude_reason"] = ""
    df.loc[mask & (df["exclude_reason"] == ""), "exclude_reason"] = reason
    return df
