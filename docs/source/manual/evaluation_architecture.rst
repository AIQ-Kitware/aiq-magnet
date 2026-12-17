Scientific evaluation architecture
===================================

MAGNET describes an experiment and reads its evidence. The independent
``aiq-magnet-evals`` package acquires a native measurement and publishes a
checksummed bundle. Infer Stack resolves and leases managed deployments.
Standalone evaluator calls can use external providers or their own servers.

Requests and evidence
---------------------

The evaluator accepts its original request format. An Inspect request can
also supply ``inspect_config``, a serializable single-task call with
``tasks``, ``task_args``, ``model``, ``model_args``, ``model_roles``
and Inspect evaluation options. Model bindings can add declared revision
and cache information for the same role. Conflicting values fail validation.
The adapter retains control of run-owned arguments such as log location.
MAGNET can sweep ``evaluate.inspect_config`` over mappings without importing
Inspect or adding recipe fields for individual Inspect options. An Inspect
role can use a serialized model configuration with its own model arguments
and generation settings.

HELM recipes can supply ``helm_config.run_entries`` with one native CLI run
entry per request. Use HELM's run expanders and name a registered model
deployment with ``model_deployment=``. The worker expands the entry with HELM
and records the resulting run specs and public registry facts. Equivalent
legacy and native requests use the same measurement identity within the same
adapter version. Native batches and richer field-level sweeps remain open.

Keep model family and architecture metadata separate from checkpoint
identity, serving realization and per-request inference settings. Native
settings retain their engine semantics. Common fields should carry a stable
meaning and an identifiable source. Record caller declarations, effective
native settings and runtime observations with their provenance. Unknown
values remain unknown. A lease descriptor identifies the configured
deployment assigned to the job. Loaded-weight attestation requires evidence
from the runtime itself.

Managed measurements bind the Infer Stack digest for each leased model role.
Saved measurements can expose model reference, revision, serving engine,
quantization, dtype and the explicitly configured KV-cache dtype. The
queryable fields complement the serving digest. An explicitly declared
``expected_serving_digests`` mapping can pin the desired role configurations.
Credentials remain runtime inputs. Architecture and provider metadata,
effective defaults from more engines, and per-request observations can be
added as supported sources become available.

For selected HELM measurements, ``metrics.<node>.models.primary.configuration.resolved``
exposes generation, model metadata and registry deployment fields. Inspect
exposes resolved generation settings under the corresponding model role.
The saved measurement bundle retains the effective records reported by the
framework. A revision in ``models.<role>.binding`` is the declared binding
revision.

A benchmark item is meaningful in the context of its benchmark, dataset
revision and native task namespace. Model roles and epochs distinguish
observations of that item. Normalized samples provide scores and available
trajectory detail. Full native artifacts retain engine-specific detail.
Cross-run joins require explicit alignment of task, item and revision.
Scientific analysis chooses its own population, evidence and uncertainty.

Planning and execution
----------------------

Ordinary scheduling on the Harbor integration branch constructs the DAG
from declared inputs. The node ID identifies that work, independently of
the runtime measurement and native artifact identities. The job resolves
native configuration in the target worker, resolves managed serving facts,
checks the native store under its acquisition lock, and leases only for
uncached execution. The leased child verifies the assigned configuration.
A complete scheduler output uses the ordinary file-existence check. A new
declared revision or an explicit refresh requests new work. Historical
evidence remains attached to the conditions under which it was collected.

The `offline planning decision <https://github.com/AIQ-Kitware/aiq-magnet-evals/blob/main/docs/adrs/0013-offline-command-planning.md>`_
defines the boundary. The integration adapts the planning and completion
changes from ``dev/native-result-bundles`` to the Harbor branch. The
``magnet.backends.aiq_evals`` import path remains the entry point here.

Native runs and experiment reports
-----------------------------------

The evaluator owns measurement-level bundles, including native bytes,
normalized evidence and integrity manifests. MAGNET owns experiment-level
bundles, including cards, claims, selected evidence and invocation records.
An ordinary experiment reads its own available cells. Combining results
across experiments is an explicit analysis operation.

`PR 105 <https://github.com/AIQ-Kitware/aiq-magnet/pull/105>`_ implements
experiment-level saved-result discovery and readout, Markdown, text and JSON
reports, portable supporting artifacts, integrity checks and invocation
provenance. Its ``magnet results list/show/export/verify`` commands and
``ResultBundle.artifact_path`` are the integration point for carrying
measurement bundles as supporting artifacts. This reporting work is on
``dev/native-result-bundles-main``. Its integration is deferred.

Future evaluation-level formatters should consume saved measurement bundles
without executing a job or altering the canonical bytes. Native artifact
extraction and conversion to a third-party schema have different fidelity
guarantees. EEE is an optional future conversion, gated by fixture-backed
capabilities and downstream requirements. See the evaluator's ADRs 0007
and 0008. A formatter can record omissions and format versions. Experiment
exports should reuse the existing supporting-artifact mechanism.

Implementation sequence
-----------------------

The first slice connects offline scheduling, one native Inspect request
path, serving evidence, and compatibility with existing request and result
formats. The next slice adds HELM-native run entries and per-role Inspect
settings backed by native fixtures. Expand common facts and item semantics
when concrete analyses need them. Deliver experiment reporting separately
and evaluate optional conversions against named consumer requirements.

The integration check uses Inspect 0.3.272 and its deterministic task with
two Infer Stack null-backend leases. It reads distinct KV-cache settings
from saved MAGNET evidence and reuses the legacy request's result through
the native request path. This checks acquisition, queryability and reuse.
It supplies no measurement of KV-cache precision on a loaded model.
