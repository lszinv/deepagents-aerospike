# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added

- `create_aerospike_checkpointer` for persisting Deep Agents checkpoints in Aerospike without a fork of Deep Agents.
- Source installation with the released Aerospike Python SDK 1.1.0 and a pinned upstream Git revision of the SDK-compatible LangGraph saver.
- Tests that verify synchronous and asynchronous Deep Agents invocations against a live Aerospike server.
