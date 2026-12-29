"""Unit tests for create_aerospike_checkpointer factory — no network required."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
from aerospike_sdk import AerospikeError, Behavior

from deepagents_aerospike import create_aerospike_checkpointer


def test_invalid_host_empty():
    """Empty string host is rejected before any network call."""
    with pytest.raises(ValueError, match="host must be a non-empty string"):
        create_aerospike_checkpointer(host="", port=3000)


def test_invalid_host_whitespace():
    """Whitespace-only host is rejected before any network call."""
    with pytest.raises(ValueError, match="host must be a non-empty string"):
        create_aerospike_checkpointer(host="  ", port=3000)


def test_invalid_host_non_string():
    """Non-string host is rejected before any network call."""
    with pytest.raises((ValueError, TypeError), match="host must be a non-empty string"):
        create_aerospike_checkpointer(host=None, port=3000)


def test_invalid_port_zero():
    """Port zero is rejected before any network call."""
    with pytest.raises(ValueError, match="port must be between 1 and 65535"):
        create_aerospike_checkpointer(host="localhost", port=0)


def test_invalid_port_too_large():
    """Port above the maximum is rejected before any network call."""
    with pytest.raises(ValueError, match="port must be between 1 and 65535"):
        create_aerospike_checkpointer(host="localhost", port=65536)


def test_invalid_port_negative():
    """Negative port is rejected before any network call."""
    with pytest.raises(ValueError, match="port must be between 1 and 65535"):
        create_aerospike_checkpointer(host="localhost", port=-1)


def test_boundary_port_min(monkeypatch):
    """Port 1 passes validation; a connection failure is propagated as-is."""

    def _connect(*args, **kwargs):
        raise AerospikeError("connection refused")

    monkeypatch.setattr("deepagents_aerospike._factory.ClusterDefinition.connect", _connect)
    with pytest.raises(AerospikeError, match="connection refused"):
        create_aerospike_checkpointer(host="localhost", port=1)


def test_boundary_port_max(monkeypatch):
    """Port 65535 passes validation; a connection failure is propagated as-is."""

    def _connect(*args, **kwargs):
        raise AerospikeError("connection refused")

    monkeypatch.setattr("deepagents_aerospike._factory.ClusterDefinition.connect", _connect)
    with pytest.raises(AerospikeError, match="connection refused"):
        create_aerospike_checkpointer(host="localhost", port=65535)


def test_invalid_namespace_empty():
    """Empty string namespace is rejected before any network call."""
    with pytest.raises(ValueError, match="namespace must be a non-empty string"):
        create_aerospike_checkpointer(host="localhost", port=3000, namespace="")


def test_invalid_namespace_whitespace():
    """Whitespace-only namespace is rejected before any network call."""
    with pytest.raises(ValueError, match="namespace must be a non-empty string"):
        create_aerospike_checkpointer(host="localhost", port=3000, namespace="   ")


def test_invalid_ttl_negative():
    """Negative ttl_minutes is rejected before any network call."""
    with pytest.raises(ValueError, match="ttl_minutes must be positive"):
        create_aerospike_checkpointer(host="localhost", port=3000, ttl_minutes=-1)


def test_invalid_ttl_zero():
    """Zero ttl_minutes is rejected before any network call."""
    with pytest.raises(ValueError, match="ttl_minutes must be positive"):
        create_aerospike_checkpointer(host="localhost", port=3000, ttl_minutes=0)


def test_valid_config_no_server(monkeypatch):
    """Valid configuration passes validation and propagates connection failures."""

    def _connect(*args, **kwargs):
        raise AerospikeError("connection refused")

    monkeypatch.setattr("deepagents_aerospike._factory.ClusterDefinition.connect", _connect)
    with pytest.raises(AerospikeError, match="connection refused"):
        create_aerospike_checkpointer(
            host="localhost",
            port=3000,
            namespace="test",
            ttl_minutes=60,
        )


def test_valid_config_no_ttl(monkeypatch):
    """Default TTL passes validation and propagates connection failures."""

    def _connect(*args, **kwargs):
        raise AerospikeError("connection refused")

    monkeypatch.setattr("deepagents_aerospike._factory.ClusterDefinition.connect", _connect)
    with pytest.raises(AerospikeError, match="connection refused"):
        create_aerospike_checkpointer(host="localhost", port=3000)


@pytest.mark.parametrize("port", [True, False, 3000.0, "3000", None])
def test_invalid_port_type(port):
    with pytest.raises(ValueError, match="port must be between 1 and 65535"):
        create_aerospike_checkpointer(host="localhost", port=port)


@pytest.mark.parametrize("ttl", [True, False, 1.5, "60"])
def test_invalid_ttl_type(ttl):
    with pytest.raises(ValueError, match="ttl_minutes must be positive"):
        create_aerospike_checkpointer(host="localhost", port=3000, ttl_minutes=ttl)


@pytest.mark.parametrize("ttl_minutes", [71_582_789, 2**32])
def test_ttl_too_large_is_rejected_before_connecting(monkeypatch, ttl_minutes):
    cluster_definition = Mock()
    monkeypatch.setattr("deepagents_aerospike._factory.ClusterDefinition", cluster_definition)

    with pytest.raises(ValueError, match=r"^ttl_minutes must be positive and at most 71582788"):
        create_aerospike_checkpointer(host="localhost", port=3000, ttl_minutes=ttl_minutes)

    cluster_definition.assert_not_called()


@pytest.mark.parametrize(
    ("ttl_kwargs", "expected_ttl"),
    [
        ({}, None),
        ({"ttl_minutes": 7}, {"default_ttl": 7}),
        ({"ttl_minutes": 71_582_788}, {"default_ttl": 71_582_788}),
    ],
    ids=["ttl-omitted", "ttl-minutes", "ttl-wire-boundary"],
)
def test_factory_normalizes_and_forwards_config(monkeypatch, ttl_kwargs, expected_ttl):
    cluster_definition = Mock()
    saver_factory = Mock()
    monkeypatch.setattr("deepagents_aerospike._factory.ClusterDefinition", cluster_definition)
    monkeypatch.setattr("deepagents_aerospike._factory.AerospikeSaver", saver_factory)

    saver = create_aerospike_checkpointer(host=" example.org\t", port=3010, namespace="\n checkpoints ", **ttl_kwargs)

    cluster_definition.assert_called_once_with("example.org", 3010)
    cluster_definition.return_value.connect.assert_called_once_with()
    cluster = cluster_definition.return_value.connect.return_value
    cluster.create_session.assert_called_once_with(Behavior.DEFAULT)
    saver_factory.assert_called_once_with(
        session=cluster.create_session.return_value,
        namespace="checkpoints",
        ttl=expected_ttl,
        cluster=cluster,
    )
    assert saver is saver_factory.return_value


@pytest.mark.parametrize("stage", ["session", "saver"])
@pytest.mark.parametrize("error_type", [AerospikeError, RuntimeError])
@pytest.mark.parametrize("close_fails", [False, True])
def test_initialization_failure_closes_cluster(monkeypatch, stage, error_type, close_fails):
    cluster = Mock()
    monkeypatch.setattr("deepagents_aerospike._factory.ClusterDefinition.connect", Mock(return_value=cluster))
    failure = error_type("initialization failed")
    if stage == "session":
        cluster.create_session.side_effect = failure
    else:
        monkeypatch.setattr("deepagents_aerospike._factory.AerospikeSaver", Mock(side_effect=failure))
    if close_fails:
        cluster.close.side_effect = RuntimeError("close failed")

    with pytest.raises(error_type, match="initialization failed") as exc:
        create_aerospike_checkpointer(host="localhost", port=3000)

    assert exc.value is failure
    assert any("localhost:3000 namespace=test" in note for note in failure.__notes__)
    cluster.close.assert_called_once()


def test_saver_owns_cluster(monkeypatch):
    cluster = Mock()
    monkeypatch.setattr("deepagents_aerospike._factory.ClusterDefinition.connect", Mock(return_value=cluster))

    saver = create_aerospike_checkpointer(host="localhost", port=3000)
    cluster.close.assert_not_called()
    saver.close()
    cluster.close.assert_called_once()
