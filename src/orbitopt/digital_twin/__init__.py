"""Event and synchronization semantics for the integrated digital twin (E23-01).

Contract layer: typed coupled workflows (stages, events, couplings,
synchronization policy) and artifact manifests. E23-02 composes and
qualifies coupled runs under these contracts in
:mod:`.composition` and :mod:`.qualification`.
"""
from .contracts import (DOMAINS, EVENT_HANDLINGS, EVENT_KINDS, EVENT_ORIGINS,
                        INTERPOLATIONS, MISSION_FRAMES, NOT_MODELLED,
                        PAYLOADS_BY_DOMAIN, SAMPLING_MODES, SCHEMA_FILE,
                        SCHEMA_VERSION, STAGE_KINDS_BY_DOMAIN, SYNC_MODES,
                        CoupledArtifactManifest, CoupledWorkflow, Coupling,
                        SynchronizationPolicy, TwinContractError, TwinEvent,
                        TwinStage, sort_events, validate_document)

__all__ = [
    "DOMAINS", "EVENT_HANDLINGS", "EVENT_KINDS", "EVENT_ORIGINS",
    "INTERPOLATIONS", "MISSION_FRAMES", "NOT_MODELLED", "PAYLOADS_BY_DOMAIN",
    "SAMPLING_MODES", "SCHEMA_FILE", "SCHEMA_VERSION", "STAGE_KINDS_BY_DOMAIN",
    "SYNC_MODES", "CoupledArtifactManifest", "CoupledWorkflow", "Coupling",
    "SynchronizationPolicy", "TwinContractError", "TwinEvent", "TwinStage",
    "sort_events", "validate_document",
]
