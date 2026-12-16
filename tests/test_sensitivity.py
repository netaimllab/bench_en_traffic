from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.sensitivity import build, rank_correlations


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    output = tmp_path_factory.mktemp("sensitivity")
    build(output)
    assert (output / "figures/Figure_5.pdf").read_bytes().startswith(b"%PDF")
    return output / "tables"


def test_exclusions_and_support(results: Path):
    data = pd.read_csv(results / "sensitivity.csv").set_index("dataset")
    assert data.evaluable.sum() == 4506
    assert data.retained.to_dict() == {"tls_year22": 1754, "quicext25": 1575, "quic22": 1162}
    assert (data.edi - data.excluded_edi).abs().max() < .0021
    assert data.loc["quicext25", "timing_adjusted"] == pytest.approx(.294, abs=.0001)
    assert data.loc["tls_year22", "size_adjusted"] == pytest.approx(.697, abs=.0005)


def test_adjustment_uses_both_ranked_counts():
    x, y = np.array([2, 7, 6, 3, 1, 2]), np.array([8, 1, 4, 3, 5, 2])
    n, m = np.array([1, 3, 2, 4, 3, 5]), np.array([2, 6, 5, 1, 4, 4])
    original = rank_correlations(x, y, n, m)
    assert rank_correlations(x**2, y, m, n**2) == pytest.approx(original)
    with pytest.raises(ValueError, match="Undefined partial"):
        rank_correlations(n, x, n, m)


def test_calibration(results: Path):
    data = pd.read_csv(results / "calibration.csv")
    assert (data.both + data.edi_only == data["flags"]).all()
    assert (data.both + data.edi_only + data.rank_only + data.neither == data.n).all()
    tls = data[(data.dataset == "tls_year22") & (data.protocol == "S3")].set_index("reference")
    assert tls.n.eq(1746).all()
    assert tls["flags"].to_dict() == {
        "S1-TLS-primary": 1052, "S1-TLS-robustness-a": 1249, "S1-TLS-robustness-b": 1252
    }
    assert tls.s3_minus_s2.between(.0756, .0766).all()
    assert tls.scale_only.between(.602, .605).all()
    june = tls.loc["S1-TLS-primary"]
    assert (june.both, june.edi_only, june.rank_only) == (901, 151, 175)


def test_omissions_and_observed_example(results: Path):
    deleted = pd.read_csv(results / "omitted_designs.csv")
    assert len(deleted) == 40
    assert deleted.edi.gt(0).all() and deleted.shared.lt(0).all()
    ranks = pd.read_csv(results / "application_ranks.csv", index_col=0, header=[0, 1])
    assert ranks.loc["PSIZE_BIN8_REV"].tolist() == [11, 13, 13, 4, 4, 5]
    assert ranks.loc["PSIZE_BIN5"].tolist() == [12, 11, 12, 9, 10, 10]
    assert (ranks <= 10).sum().eq(10).all()
    sample = pd.read_csv(results / "application_comparisons.csv")
    assert sample.seed_t1.tolist() == [42, 456, 2026]
    assert sample.s1_shared_mean.round(2).eq(8.78).all()
    assert sample.macro_f1_t1.mean() == pytest.approx(.749029, abs=1e-6)
    assert sample.macro_f1_t2.mean() == pytest.approx(.763557, abs=1e-6)
    assert sample.flag_70.all() and not sample.flag_80.any()
    assert sample.threshold_70.round(5).eq(.05221).all()
    assert sample.threshold_80.round(5).eq(.05440).all()
