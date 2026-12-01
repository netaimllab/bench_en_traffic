from pathlib import Path

import pandas as pd
import pytest

from analysis.matched_psi.analysis import class_record
from analysis.matched_psi.engine import draw_indices
from scripts.build_tables import build_mlp_protocol_table


TABLES = (Path(__file__).resolve().parents[1] / "evidence/core"
          / "mlp_ig_tls_ig256_ediq95/results/tables")


def test_matched_psi_library_imports():
    assert callable(class_record) and callable(draw_indices)


def test_ig_diagnostics_cover_both_frozen_model_endpoints():
    fits, stability, roles = (pd.read_csv(TABLES / name) for name in
                              ("predictive_metrics.csv", "stability_metrics.csv", "ig_role_diagnostics.csv"))
    result = build_mlp_protocol_table(fits, stability, roles).set_index("protocol_id")
    assert result.loc["S2_forward_time", "n_roles"] == 18
    assert result.sampled_attributions.sum() == 32991
    assert result.repeated_samples.sum() == 330
    assert result.max_mean_completeness_error.max() == pytest.approx(.00428, abs=.000005)
    with pytest.raises(ValueError, match="each S2 training endpoint"):
        build_mlp_protocol_table(fits, stability, roles[roles.role == "test"])
