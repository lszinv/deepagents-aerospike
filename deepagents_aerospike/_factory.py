"""Factory for constructing an Aerospike-backed LangGraph checkpoint saver.

The helper in this module handles input validation and a single synchronous
Aerospike client session so callers can pass the result directly to
`create_deep_agent(checkpointer=...)`. Callers close the saver when finished.
"""

from __future__ import annotations

import contextlib
import logging

from aerospike_sdk import AerospikeError, Behavior
from aerospike_sdk.sync import ClusterDefinition
from langgraph.checkpoint.aerospike import AerospikeSaver

logger = logging.getLogger(__name__)

_MIN_PORT = 1
_MAX_PORT = 65535
# The SDK encodes TTL in u32 seconds. The two highest values represent -1 and -2
# (never expire and preserve the existing TTL), not positive durations.
_MAX_TTL_MINUTES = ((1 << 32) - 3) // 60


def _validate_config(host: str, port: int, namespace: str, ttl_minutes: int | None) -> None:
    if not isinstance(host, str) or not host.strip():
        msg = f"host must be a non-empty string, got {host!r}"
        raise ValueError(msg)
    if isinstance(port, bool) or not isinstance(port, int) or not (_MIN_PORT <= port <= _MAX_PORT):
        msg = f"port must be between {_MIN_PORT} and {_MAX_PORT}, got {port!r}"
        raise ValueError(msg)
    if not isinstance(namespace, str) or not namespace.strip():
        msg = f"namespace must be a non-empty string, got {namespace!r}"
        raise ValueError(msg)
    if ttl_minutes is not None and (isinstance(ttl_minutes, bool) or not isinstance(ttl_minutes, int) or ttl_minutes <= 0):
        msg = f"ttl_minutes must be positive or None, got {ttl_minutes!r}"
        raise ValueError(msg)
    if ttl_minutes is not None and ttl_minutes > _MAX_TTL_MINUTES:
        msg = f"ttl_minutes must be positive and at most {_MAX_TTL_MINUTES} to fit the SDK's record TTL field"
        raise ValueError(msg)


def create_aerospike_checkpointer(
    host: str,
    port: int,
    namespace: str = "test",
    *,
    ttl_minutes: int | None = None,
) -> AerospikeSaver:
    """Create an `AerospikeSaver` wired to a single Aerospike session.

    Validates all inputs before connecting synchronously, then returns an
    `AerospikeSaver` that owns the cluster. Call `close()` on the saver when it is
    no longer needed.

    Args:
        host: Aerospike server hostname or IP address. Surrounding whitespace is stripped.
        port: Aerospike server port. Must be between 1 and 65535 inclusive.
        namespace: Aerospike namespace for checkpoint records. Surrounding whitespace is stripped.
        ttl_minutes: Optional positive integer TTL in minutes. When provided, the
            saver applies a default record TTL of `ttl_minutes * 60` seconds.
            The SDK wire format permits at most 71,582,788 whole minutes after
            excluding reserved TTL values; the server may enforce a lower limit
            or reject TTLs depending on namespace configuration. If omitted,
            the saver leaves the TTL to the server.

    Returns:
        An `AerospikeSaver` instance ready to use as a LangGraph checkpointer.

    Raises:
        ValueError: If `host`, `port`, `namespace`, or `ttl_minutes` fail validation.
        Exception: If the Aerospike cluster, session, or saver cannot be created. The original
            SDK exception type is preserved and annotated with context.

    Example:
        ```python
            from deepagents import create_deep_agent
            from deepagents_aerospike import create_aerospike_checkpointer

            checkpointer = create_aerospike_checkpointer(
                host="localhost",
                port=3000,
                namespace="test",
                ttl_minutes=60,
            )

            try:
                agent = create_deep_agent(model=model, tools=tools, checkpointer=checkpointer)
                # Use the agent while the checkpointer is open.
            finally:
                checkpointer.close()
        ```
    """
    _validate_config(host, port, namespace, ttl_minutes)
    host = host.strip()
    namespace = namespace.strip()

    logger.debug("Connecting to Aerospike at %s:%s namespace=%s", host, port, namespace)
    try:
        cluster = ClusterDefinition(host, port).connect()
    except AerospikeError as e:
        e.add_note(f"Failed to connect to Aerospike at {host}:{port}")
        raise

    try:
        session = cluster.create_session(Behavior.DEFAULT)
        ttl = {"default_ttl": ttl_minutes} if ttl_minutes is not None else None
        return AerospikeSaver(session=session, namespace=namespace, ttl=ttl, cluster=cluster)
    except Exception as e:
        with contextlib.suppress(Exception):
            cluster.close()
        e.add_note(f"Failed to initialize Aerospike checkpointer at {host}:{port} namespace={namespace}")
        raise
