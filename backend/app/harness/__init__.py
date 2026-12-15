"""Manifold's native agent harness (Phase 119).

A durable, streaming coding and general agent runtime for local and
open-weight models (and any model the gateway can reach). Sessions live in
SQLite and survive restarts; every action goes through Manifold's guarded
paths, approval gates and audit log. See DECISIONS.md "Phase 119".

The package's public face is four names: HarnessRuntime (sessions and their
run loops), HarnessStore (the domain layer over the database), EventHub
(the durable event feed) and HarnessError (a refusal with an HTTP status).
"""

from app.harness.events import EventHub
from app.harness.persistence import HarnessStore
from app.harness.runtime import HarnessError, HarnessRuntime
from app.harness.swarm import SwarmOrchestrator

__all__ = [
    "EventHub", "HarnessError", "HarnessRuntime", "HarnessStore",
    "SwarmOrchestrator",
]
