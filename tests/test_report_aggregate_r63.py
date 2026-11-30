"""Offline coverage for the pure metric-aggregation helper (R63).

Target: ``ttsbench.utils.report._aggregate_metrics`` -- a dict-in/dict-out
function that averages numeric benchmark metrics per model.  It reads no
files, opens no DB, loads no model and runs no ASR; all fixtures below are
plain in-memory dictionaries.  Importing the module pulls in ``tabulate``
(available offline) but does not call it here.
"""
import pytest

from ttsbench.utils.report import _aggregate_metrics


def _out(model, metrics):
    return {"model": model, "metrics": metrics}


def test_empty_outputs():
    assert _aggregate_metrics([]) == {}


def test_averages_numeric_metrics_per_model():
    outputs = [
        _out("a", {"rtf": 0.2, "wer": 0.10}),
        _out("a", {"rtf": 0.4, "wer": 0.30}),
        _out("a", {"rtf": 0.6, "wer": 0.50}),
    ]
    result = _aggregate_metrics(outputs)
    assert set(result) == {"a"}
    assert result["a"]["rtf"] == pytest.approx(0.4)
    assert result["a"]["wer"] == pytest.approx(0.3)


def test_models_are_aggregated_independently():
    outputs = [
        _out("piper", {"duration_s": 1.0}),
        _out("piper", {"duration_s": 3.0}),
        _out("xtts", {"duration_s": 10.0}),
    ]
    result = _aggregate_metrics(outputs)
    assert set(result) == {"piper", "xtts"}
    assert result["piper"]["duration_s"] == pytest.approx(2.0)
    assert result["xtts"]["duration_s"] == pytest.approx(10.0)


def test_non_numeric_metric_values_are_ignored():
    # A model whose only "metrics" are non-numeric produces no entry at all.
    only_text = [_out("a", {"note": "hello", "missing": None})]
    assert _aggregate_metrics(only_text) == {}

    # Mixed metrics: only the numeric ones contribute to the average.
    mixed = [
        _out("a", {"rtf": 0.2, "note": "hello", "missing": None}),
        _out("a", {"rtf": 0.4, "note": "world"}),
    ]
    result = _aggregate_metrics(mixed)
    assert set(result) == {"a"}
    assert set(result["a"]) == {"rtf"}
    assert result["a"]["rtf"] == pytest.approx(0.3)


def test_boolean_values_are_currently_counted_as_numbers():
    # Pins current behavior: bool is an int subclass, so isinstance(True, int)
    # is true and float(True)/float(False) contribute 1.0/0.0.  Documented so a
    # future decision to exclude bools is an intentional, visible change.
    outputs = [_out("b", {"flag": True, "off": False})]
    result = _aggregate_metrics(outputs)
    assert result["b"]["flag"] == pytest.approx(1.0)
    assert result["b"]["off"] == pytest.approx(0.0)
