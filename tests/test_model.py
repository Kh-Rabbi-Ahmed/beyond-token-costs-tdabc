import numpy as np
import pytest

from track3 import config as cfg
from track3 import model


def test_gate_dynamics_bounds():
    attempts, escalation, false_accept = model.gate_dynamics(0.8, 4.0, 0.6, 0.3, 3, cfg.THRESHOLDS)
    assert np.all(attempts >= 1) and np.all(attempts <= 4)
    assert np.all((escalation >= 0) & (escalation <= 1))
    assert np.all((false_accept >= 0) & (false_accept <= 0.2 + 1e-12))


def test_escalation_nondecreasing_in_threshold():
    _, escalation, _ = model.gate_dynamics(0.8, 4.0, 0.6, 0.0, 3, cfg.THRESHOLDS)
    assert np.all(np.diff(escalation) >= -1e-12)


def test_false_accept_nonincreasing_in_threshold():
    _, _, false_accept = model.gate_dynamics(0.8, 4.0, 0.6, 0.0, 0, cfg.THRESHOLDS)
    assert np.all(np.diff(false_accept) <= 1e-12)


def test_retries_reduce_escalation():
    _, single, _ = model.gate_dynamics(0.8, 4.0, 0.9, 0.0, 0, cfg.THRESHOLDS)
    _, retried, _ = model.gate_dynamics(0.8, 4.0, 0.9, 0.0, 3, cfg.THRESHOLDS)
    interior = slice(1, -1)
    assert np.all(retried[interior] < single[interior])


def test_credit_error_mix_two_rate_limits():
    params = model.sample_parameters(np.random.default_rng(1), 5)
    anchor = model.CreditAnchor(0.172, 16000.0)
    accuracy, _ = model.credit_error_mix(0, params, "two_rate", anchor, catch=0.0, agree=1.0)
    assert accuracy == pytest.approx(1 - 0.172)


def test_loss_basis_changes_credit_value_only():
    anchor = model.CreditAnchor(0.172, 16000.0)
    credit = model.Activity(1677.0, 16.7, 1.8, True)
    complete = model.Activity(2416.0, 6.5, 1.0, False)
    _, per_application = model.simulate(credit, 1.0, anchor, 200, 5, loss_basis="application")
    _, per_decision = model.simulate(credit, 1.0, anchor, 200, 5, loss_basis="decision")
    assert model.summarize(per_application, credit, 1.0)["p_pos"] >= model.summarize(per_decision, credit, 1.0)["p_pos"]
    _, first = model.simulate(complete, 0.5, anchor, 200, 5, loss_basis="application")
    _, second = model.simulate(complete, 0.5, anchor, 200, 5, loss_basis="decision")
    assert [r["value"] for r in first] == [r["value"] for r in second]


def test_closed_form_matches_simulation():
    from track3 import validation

    table = validation.validate(draws=40000, seed=3)
    for key in ("attempts", "escalation", "false_accept"):
        gap = (table[f"{key}_closed"] - table[f"{key}_simulated"]).abs().max()
        assert gap < 0.02


def test_scaled_payload_scales_minutes_and_costs():
    from track3 import sensitivity

    payload = {
        "credit": {"tasks": 1.0, "minutes": 10.0, "decisions": 1.0},
        "complete": {"tasks": 1.0, "minutes": 5.0, "decisions": 1.0},
        "allocated_monthly_cost": {"process": 100.0, "credit": 40.0, "complete": 20.0},
    }
    scaled = sensitivity.scaled_payload(payload, 1.2)
    assert scaled["credit"]["minutes"] == pytest.approx(12.0)
    assert scaled["allocated_monthly_cost"]["process"] == pytest.approx(120.0)
    assert payload["credit"]["minutes"] == 10.0


def test_no_deployment_at_zero_release():
    from track3 import simulation
    from track3.inputs import load_inputs

    table = simulation.release_rule(load_inputs(), 100, 1)
    zero = table[table["release"] == 0.0]
    assert (zero["share_paying"] == 0).all()
