"""Chronological windows with labels available strictly before the next block starts."""
import numpy as np


def split_indices(n, horizon):
    validation_start = int(n * .60)
    test_start = validation_start + int(n * .20)
    train = np.arange(validation_start - horizon)
    validation = np.arange(validation_start, test_start - horizon)
    test = np.arange(test_start, n)
    if not len(train) or not len(validation) or not len(test):
        raise ValueError("Insufficient windows for the delayed-label split")
    # Offsets of the lookback cancel when comparing label and issue times.
    assert train[-1] + horizon < validation[0]
    assert validation[-1] + horizon < test[0]
    return train, validation, test


def mase_scale(raw_ot, last_train_window, lookback, horizon):
    last_target = last_train_window + lookback - 1 + horizon
    history = raw_ot[:last_target + 1]
    return max(float(np.mean(np.abs(history[horizon:] - history[:-horizon]))), 1e-6)


def trigger_records(test_indices, lookback, horizon, drift_steps, periodic_steps, **keys):
    records = []
    for kind, steps in (("PH", drift_steps), ("periodic", periodic_steps)):
        for step in steps:
            issue = int(test_indices[step]) + lookback - 1
            records.append(dict(**keys, kind=kind, test_step=int(step), issue_row=issue,
                                forecast_target_row=issue + horizon))
    return records
