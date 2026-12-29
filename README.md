# deepagents-aerospike

An external Python package that persists Deep Agents thread checkpoints in
Aerospike. It uses Deep Agents' public `checkpointer=` argument, so it works
with the released `deepagents` package and requires no changes to Deep Agents.
It does not provide a LangGraph `store=` backend for cross-thread memory.

## Install

Requires Python 3.11 or newer. **Install from a source checkout for now.**
Publishing this package alone would not make `pip install deepagents-aerospike`
work: PyPI only has `langgraph-checkpoint-aerospike` through 0.3.0, which uses
the legacy client. The SDK-compatible 0.4.0 used here is pinned to an
upstream Git revision. Wheel metadata carries the saver's
version requirement but not the Git source from `[tool.uv.sources]`.
A public release requires an SDK-compatible saver that pip can resolve from
PyPI.

From the checkout, run `uv sync --locked`. To use pip instead, run this in a
virtual environment with Git installed:

```bash
python -m pip install . \
  "langgraph-checkpoint-aerospike @ git+https://github.com/aerospike/langgraph-aerospike.git@e0a03b9ece4575de6bc5537ff1ceedbbe2b6f259#subdirectory=packages/langgraph-checkpoint-aerospike"
```

## Use With Deep Agents

For local development, start Aerospike with Docker:

```bash
docker run --rm --ulimit nofile=15000:15000 -e NSUP_PERIOD=5 \
  -p 127.0.0.1:3000:3000 aerospike/aerospike-server:8.2.0.2
```

Set `DEEPAGENTS_MODEL` to a model ID such as `provider:model` and configure
that provider's credentials before running your application:

```python
import os

from deepagents import create_deep_agent
from deepagents_aerospike import create_aerospike_checkpointer

checkpointer = create_aerospike_checkpointer("localhost", 3000, namespace="test")
try:
    agent = create_deep_agent(model=os.environ["DEEPAGENTS_MODEL"], checkpointer=checkpointer)
    config = {"configurable": {"thread_id": "example-thread"}}
    result = agent.invoke({"messages": [{"role": "user", "content": "Hello"}]}, config)
    print(result["messages"][-1].content)
finally:
    checkpointer.close()
```

Reuse the same `thread_id` on subsequent invocations to continue the
conversation, including after restarting your application. Keep the saver open
while using the agent (including `ainvoke`), then close it to release the
connection.

The factory opens one Aerospike cluster connection and delegates checkpoint
serialization, record layout, and index creation to LangGraph's
`AerospikeSaver`. Construction is synchronous and can block on connecting and
creating indexes. In an async app, create the saver once at startup before
serving requests, or use `await asyncio.to_thread(create_aerospike_checkpointer, ...)`
to keep the event loop responsive.

Use an existing namespace; the connection must be allowed to create the
saver's `thread_id` indexes if they do not already exist. Pass `ttl_minutes`
for per-record expiry. The namespace must allow TTLs, typically by setting a
nonzero `nsup-period`. When omitted, the namespace's default TTL applies.
For custom set names, TLS, or sliding TTL, configure the SDK and construct
`langgraph.checkpoint.aerospike.AerospikeSaver` directly.

The pinned saver requires a `thread_id` for checkpoint history (`list`/`alist`);
it does not list across threads. `limit` caps the results returned, not read
I/O: the saver enumerates checkpoint history and batch-reads checkpoints and
pending writes before applying it. Listing history and finding records for
thread deletion use expression-filtered scans, not the `thread_id` secondary
indexes.

## Verify

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check deepagents_aerospike
uv run --locked pytest --disable-socket tests/unit_tests
uv run --locked pytest --require-aerospike --timeout=30 tests/integration_tests
uv build
```

Integration tests use a real server and a local deterministic model; no model
API keys are needed. Use a dedicated test namespace with a nonzero
`nsup-period` for the TTL test; the Docker command above sets it. Override
`AEROSPIKE_HOST`, `AEROSPIKE_PORT`, and `AEROSPIKE_NAMESPACE` as needed
(defaults: `localhost`, `3000`, `test`). With `--require-aerospike`, live
verification fails if the server is unreachable or TTLs are disabled. Omit
the flag for local runs where these skips are acceptable.

Benchmarks live in the `deepagents/` directory of the separate
[`aerospike-benchmarks` repository](https://github.com/aerospike-examples/aerospike-benchmarks).

## License

This project is licensed under the [Apache License, Version 2.0](LICENSE).
Portions adapted from Deep Agents retain their original [MIT license and
copyright notice](LICENSE-MIT). Both notices are included in the Python
distribution.
