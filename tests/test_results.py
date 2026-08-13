"""Tests for the benchmark's metric conventions and committed results.

These run without torch or a GPU: they check that the summary CSV is internally
consistent and that the numbers quoted in the README are actually what the data
says. That is the part a reader is trusting.
"""
import os

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
SUMMARY = os.path.join(ROOT, "results", "email_ea_kvzip_summary.csv")


@pytest.fixture(scope="module")
def df():
    if not os.path.exists(SUMMARY):
        pytest.skip("results/email_ea_kvzip_summary.csv missing")
    return pd.read_csv(SUMMARY)


def test_schema(df):
    expected = {"query_id", "query_type", "config", "method", "compression_ratio",
                "latency_ms_mean", "precision", "recall", "f1", "n",
                "unresolved", "accuracy"}
    assert expected.issubset(set(df.columns))


def test_grid_is_complete(df):
    """20 queries x 2 methods x 4 ratios."""
    assert set(df["method"]) == {"ea", "kvzip"}
    assert sorted(df["compression_ratio"].unique()) == [0.2, 0.4, 0.6, 0.8]
    assert df["query_id"].nunique() == 20
    assert len(df) == 20 * 2 * 4


def test_filter_and_extract_metrics_are_disjoint(df):
    """F1 exists only for filter queries, accuracy only for extraction.

    This is why the README refuses to quote a single 'system accuracy' — there
    is no metric spanning both halves.
    """
    filt = df[df.query_type == "filter"]
    extr = df[df.query_type == "extract"]
    assert filt["f1"].notna().all()
    assert filt["accuracy"].isna().all()
    assert extr["accuracy"].notna().all()
    assert extr["f1"].isna().all()


def test_f1_is_consistent_with_precision_and_recall(df):
    filt = df[df.query_type == "filter"].copy()
    p, r = filt["precision"].values, filt["recall"].values
    expected = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    assert np.allclose(filt["f1"].values, expected, atol=1e-9)


def test_metrics_are_in_range(df):
    for col in ("precision", "recall", "f1", "accuracy"):
        v = df[col].dropna().values
        assert ((v >= 0.0) & (v <= 1.0)).all(), col
    assert (df["latency_ms_mean"] > 0).all()
    assert (df["n"] > 0).all()


def test_readme_latency_ratio_holds(df):
    """README claims a mean paired EA:KVzip latency ratio of ~1.37x."""
    piv = df.pivot_table(index=["query_id", "compression_ratio"],
                         columns="method", values="latency_ms_mean")
    ratio = (piv["kvzip"] / piv["ea"]).values
    assert ratio.mean() == pytest.approx(1.37, abs=0.02)
    assert (ratio < 2.0).all()          # no configuration reaches 2x


def test_readme_ea_filter_f1_at_max_compression(df):
    """README quotes EA filter mean F1 = 0.860 at r = 0.8."""
    sel = df[(df.method == "ea") & (df.query_type == "filter")
             & (df.compression_ratio == 0.8)]
    assert len(sel) == 10
    assert sel["f1"].mean() == pytest.approx(0.860, abs=0.002)


def test_readme_ea_extract_accuracy_at_max_compression(df):
    """README quotes EA extraction mean accuracy = 0.213 at r = 0.8."""
    sel = df[(df.method == "ea") & (df.query_type == "extract")
             & (df.compression_ratio == 0.8)]
    assert len(sel) == 10
    assert sel["accuracy"].mean() == pytest.approx(0.213, abs=0.002)


def test_scripts_are_syntactically_valid():
    """The benchmark scripts need a GPU to run, but must at least parse."""
    import ast
    d = os.path.join(ROOT, "scripts")
    files = [f for f in os.listdir(d) if f.endswith(".py")]
    assert len(files) >= 5
    for f in files:
        ast.parse(open(os.path.join(d, f)).read(), filename=f)
