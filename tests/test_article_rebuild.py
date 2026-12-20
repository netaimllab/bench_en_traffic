from pathlib import Path

import pandas as pd
import pytest

from analysis.matched_psi.analysis import class_record
from analysis.matched_psi.engine import draw_indices
from scripts.build_tables import build_mlp_protocol_table


TABLES = (
    Path(__file__).resolve().parents[1]
    / "evidence/core"
    / "mlp_ig_tls_ig256_ediq95/results/tables"
)


def test_matched_psi_library_imports():
    assert callable(class_record) and callable(draw_indices)


def test_ig_diagnostics_cover_both_frozen_model_endpoints():
    fits, stability, roles = (
        pd.read_csv(TABLES / name)
        for name in (
            "predictive_metrics.csv",
            "stability_metrics.csv",
            "ig_role_diagnostics.csv",
        )
    )
    result = build_mlp_protocol_table(fits, stability, roles).set_index("protocol_id")
    assert result.loc["S2_forward_time", "n_roles"] == 18
    assert result.sampled_attributions.sum() == 32991
    assert result.repeated_samples.sum() == 330
    assert result.max_mean_completeness_error.max() == pytest.approx(
        0.00428, abs=0.000005
    )
    with pytest.raises(ValueError, match="each S2 training endpoint"):
        build_mlp_protocol_table(fits, stability, roles[roles.role == "test"])


@pytest.fixture(scope="module")
def article(tmp_path_factory):
    from scripts.plot_core import build_displays

    destination = tmp_path_factory.mktemp("article")
    figures = build_displays(destination)
    return destination / "tables", figures


def test_protocol_means_and_shared_months(article):
    folder, (figure, _, _, _) = article
    means = pd.read_csv(folder / "protocol_means.csv").set_index(
        ["dataset", "protocol"]
    )
    # Protocol table: QUIC22 has no retraining comparison.
    order = [
        (ds, p)
        for p in ("S1", "S2", "S3")
        for ds in ("tls_year22", "quicext25", "quic22")
        if (ds, p) in means.index
    ]
    assert len(means) == 8
    assert means.loc[order, "edi"].tolist() == pytest.approx(
        [
            0.137274,
            0.143161,
            0.129960,
            0.126108,
            0.103033,
            0.095340,
            0.201961,
            0.194211,
        ],
        abs=1e-6,
    )
    assert means.loc[order, "f1"].round(3).tolist() == [
        0.696,
        0.515,
        0.628,
        0.604,
        0.457,
        0.590,
        0.684,
        0.480,
    ]
    matched = pd.read_csv(folder / "shared_test_months.csv")
    assert len(matched) == 36
    assert not matched.duplicated(["dataset", "period", "model_name", "seed"]).any()
    assert matched.difference.tolist() == pytest.approx(
        (matched.S3 - matched.S2).tolist()
    )
    for ax, period, expected, positive in zip(
        figure.axes,
        ["M-2022-8", "M-2022-10", "M-2025-1"],
        [-0.021953, 0.152826, 0.016689],
        [0, 12, 12],
        strict=True,
    ):
        group = matched[matched.period == period]
        assert group.difference.mean() == pytest.approx(expected, abs=1e-6)
        assert (group.difference > 0).sum() == positive
        stats = (
            group.groupby("model_name")
            .difference.agg(["mean", "min", "max"])
            .loc[["xgboost", "lightgbm", "random_forest", "logistic_regression"]]
        )
        assert min(ax.get_xticks()) < 0
        segments = [s for collection in ax.collections for s in collection.get_segments()]
        ticks = [s for s in segments if s[0, 1] != s[1, 1]]
        ranges = [s for s in segments if s[0, 1] == s[1, 1]]
        for i, (values, tick, line, label) in enumerate(
            zip(stats.itertuples(index=False, name=None), ticks, ranges, ax.texts, strict=True)
        ):
            mean, low, high = values
            assert tick[0, 1] < i < tick[1, 1]
            assert tick[:, 0].tolist() == pytest.approx([mean, mean])
            assert line[:, 1].tolist() == [i, i]
            assert line[:, 0].tolist() == pytest.approx([low, high])
            assert ax.get_xlim()[0] <= low <= high <= ax.get_xlim()[1]
            assert label.get_text() == f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]"


def test_equal_elapsed_months(article):
    folder, _ = article
    gaps = pd.read_csv(folder / "equal_gap_contrasts.csv")
    assert len(gaps) == 12
    assert not gaps.duplicated(["dataset", "gap_months", "model_name"]).any()
    assert gaps.s2_pairs.eq(3).all()
    assert gaps.s3_pairs.eq(gaps.gap_months.map({2: 6, 4: 3, 7: 3})).all()
    assert (gaps.edi.gt(0) & gaps.rank_drift.gt(0) & gaps.retained.lt(0)).all()
    means = gaps.groupby(["dataset", "gap_months"]).edi.mean()
    assert means.to_dict() == pytest.approx({
        ("tls_year22", 2): 0.082573,
        ("quicext25", 4): 0.092660,
        ("quicext25", 7): 0.092838,
    }, abs=0.0000005)


def test_frozen_flags_by_support(article):
    folder, _ = article
    rates = pd.read_csv(folder / "flag_rates_by_support.csv")
    qe = rates[rates.dataset == "quicext25"].set_index(["model_name", "below_ten"])
    assert qe.flagged.sum() == 210
    assert qe.evaluable.sum() == 1587
    for model, low, other in [
        ("lightgbm", (45, 89), (14, 347)),
        ("logistic_regression", (18, 130), (1, 167)),
        ("random_forest", (32, 42), (57, 380)),
        ("xgboost", (27, 74), (16, 358)),
    ]:
        for below, expected in [(True, low), (False, other)]:
            row = qe.loc[(model, below), :]
            assert (row.flagged, row.evaluable) == expected
            assert row.rate == pytest.approx(expected[0] / expected[1])


def test_sensitivity_points_and_periods(article):
    folder, (_, sensitivity, _, _) = article
    tls, qe = sensitivity.axes[0].collections
    for points, values in [
        (tls, [0.075853, 0.092331, 0.068379]),
        (qe, [0.091178, 0.118070, 0.089757]),
    ]:
        assert len(points.get_offsets()) == 8
        assert points.get_offsets()[[1, 6, 7], 0].tolist() == pytest.approx(
            values, abs=1e-6
        )
    periods = pd.read_csv(folder / "periods_and_contrasts.csv")
    contrasts = periods[(periods.comparison == "S3-S1") & (periods.grouping == "all")]
    assert contrasts[contrasts.floor == 0].edi.tolist() == pytest.approx(
        [0.064686, 0.051050], abs=1e-6
    )
    assert contrasts[contrasts.floor == 20].edi.tolist() == pytest.approx(
        [0.061655, 0.061490], abs=1e-6
    )
    tls = pd.read_csv(folder / "tls_year22_matched_frozen.csv")
    assert len(tls) == 578 and (tls.long_minus_medium > 0).sum() == 372
    example = pd.read_csv(folder / "tls_year22_application_pairs.csv")
    sample = example[
        (example.application == "appnexus")
        & (example.model_name == "random_forest")
        & example.config_id_t1.str.endswith("w03")
        & example.config_id_t2.str.endswith("w05")
    ]
    assert sorted(sample.retained) == [8, 8, 8]
    assert sample[["n_class_t1", "n_class_t2"]].min().min() == 89


def test_fixed_support_and_equal_count_contrasts(article):
    folder, _ = article
    rows = (folder / "support_contrasts.tex").read_text().splitlines()
    assert [line.rstrip(" \\") for line in rows if " & " in line] == [
        "1 & All & 187 & 0.0767 & 0.0687 & 153 & 0.0866 & 0.0840",
        "10 & All & 167 & 0.0773 & 0.0673 & 116 & 0.0892 & 0.0880",
        "20 & All & 153 & 0.0790 & 0.0652 & 71 & 0.0952 & 0.0889",
        "10 & 5 & 167 & 0.0594 & 0.0539 & 116 & 0.0670 & 0.0653",
        "10 & 10 & 167 & 0.0645 & 0.0579 & 116 & 0.0752 & 0.0747",
    ]


def test_distinct_psi_panels_and_flag_rates(article):
    folder, (_, _, psi, monitor) = article
    assert all(not ax.images for ax in psi.axes)
    assert all(not m.get_rasterized() for ax in psi.axes for m in ax.collections)
    assert [tick.get_text() for tick in psi.axes[0].get_yticklabels()].count(
        "Timing and round-trip count"
    ) == 3
    support, fixed = [
        ax.collections[0].get_array().reshape(9, -1) for ax in psi.axes[:2]
    ]
    assert support.shape == (9, 4) and fixed.shape == (9, 3)
    assert support[3, :3].round(2).tolist() == [0.55, 0.43, 0.44]
    assert fixed[3, :].round(2).tolist() == [0.21, 0.47, 0.52]
    assert fixed[7, :].round(2).tolist() == [0.04, 0.40, 0.44]
    assert support.mask[3, 3] and fixed.mask[8].all()
    assert [len(ax.lines) for ax in monitor.axes] == [3, 3, 2]
    for ax, counts in zip(
        monitor.axes,
        [
            [145 / 1181, 470 / 1756, 1052 / 1746],
            [133 / 536, 210 / 1587, 772 / 1590],
            [112 / 574, 137 / 1163],
        ],
    ):
        assert [line.get_ydata()[2] / 100 for line in ax.lines] == pytest.approx(counts)
    budgets = pd.read_csv(folder / "temporal_budgets.csv")
    small = budgets[budgets.dataset == "quic22"].set_index("cap").loc[10]
    assert small.fixed_agreement == pytest.approx(0.783892, abs=1e-6)
    assert (budgets.agreement > budgets.fixed_agreement).sum() == 4
    assert small.attainment == pytest.approx(1051 / 1163)
    assert small.kappa == pytest.approx(0.4896, abs=0.0001)
