import numpy as np
import pytest

from radiologyai.v3_gate_validators.check_g6_pms_log import (
    G6PmsLogRecord,
    audit_monitored_pms,
    audit_window,
)


def test_computed_shift_overrides_declared_value() -> None:
    record = G6PmsLogRecord(True, True, 1.0, True, True, 0)
    x = np.tile([0.1, 0.9], (16, 1))
    y = np.tile([0.9, 0.1], (12, 1))
    window, audit = audit_monitored_pms(record, x, y)
    assert window == audit_window(x, y)
    assert window.p_value == 0.001
    assert audit.drift_escalation_required
    assert record.label_free_bbsd_mmd_p_value == 1.0
    assert audit_window(x, x).p_value == 1.0
    missing, blocked = audit_monitored_pms(record, x, x[:0])
    assert missing.p_value is None
    assert blocked.drift_escalation_required
    assert not blocked.compliant


def test_window_rejects_invalid_inputs() -> None:
    x = np.ones((4, 1))
    with pytest.raises(ValueError, match="budget"):
        audit_window(x, x, permutations=99)
    with pytest.raises(ValueError, match="dimensions"):
        audit_window(x, x.ravel())
    with pytest.raises(ValueError, match="finite"):
        audit_window(x, x * np.nan)
    with pytest.raises(ValueError, match="2048"):
        audit_window(x, np.ones((2048, 1)))
