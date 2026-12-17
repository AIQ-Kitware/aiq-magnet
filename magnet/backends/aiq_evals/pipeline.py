"""kwdagger node that obtains one evaluation through ``magnet_evals`` (plan M2/M3).

``EvaluationNode`` converts recipe parameters into an ``magnet_evals``
``EvaluationRequest`` and runs :mod:`magnet.backends.aiq_evals.cli.run_node`.
It projects the result into exactly one flat kwdagger row. It owns no
engine-specific execution logic: ``engine`` names the evaluation engine
(``helm``, ``olmo_eval``, ``inspect_ai``), while the recipe's ``backend`` stays
the kwdagger/cmd_queue scheduler (``serial``, ``tmux``, ...).

Planning and runtime identity:

* Node IDs and commands are built from declared configuration only. Planning
  does not import native engines, query serving catalogs or run subprocesses.
* The generated command resolves native facts in the execution environment.
  Its runtime measurement identity belongs to the evaluator's shared store;
  a different kwdagger node can reuse that same native measurement.
* With leasing, the executing gate binds serving facts and resolves the request
  before checking the store. A cached result needs no model lease. The gate's
  runtime handoff file is shared with its container/worker and leased child.
* Completed nodes use kwdagger's output-existence check and shell ``test -e``.
  They do not launch a Python guard or native resolver. To refresh changed
  undeclared inputs, request execution explicitly or declare a new revision.
* Legacy rendered commands with explicit identity arguments remain supported.

Evidence (M4/M5): ``evaluation.json`` records *which* run and *how* to project
it (selector, coverage policy), never the claim-facing values themselves.
Every load recomputes the row from the run after full validation, and checks
the recorded projection, identities, and request against kwdagger's own
scheduling record for that directory (its ``invoke.sh``). Editing
``evaluation.json`` therefore cannot change what a claim sees. A node that
fails any check becomes an ineligible row with the reason (never a score)
instead of aborting aggregation, and kwdagger's mtime-keyed row cache is
bypassed so a later change to the run is noticed.

Native reuse is ``magnet_evals.ensure`` against a shared store. Acquisition is
single-flight in that store, so nodes that differ only in ``select`` (for
example a selector matrix) and run concurrently execute the native evaluation
once; the others wait and reuse it. The run must be the acquisition slot the
node was scheduled for (the canonical run, or the scheduled import's slot), so
``evaluation.json`` cannot redirect a node to another valid bundle.

Leasing (M8): ``endpoint`` (primary) and ``endpoints`` (``{role: alias}``) name
infer-stack aliases; one lease holds them all. With leasing enabled the node
runs a gate on the host that takes the store's acquisition lock and only then
decides: a stored run is reused without any lease, and otherwise the leased
child (lease, container, ``run_node``) runs while the gate holds the lock. So
concurrent nodes for one measurement start one lease, and a run that vanished
after scheduling is still leased. Per-role endpoints reach the engine where it
supports them (Inspect auxiliary roles; OLMo Eval primary only; HELM none).
"""
from __future__ import annotations

import contextlib
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

from magnet.process_node import MagnetProcessNode

REQUEST_KEYS = (
    'engine', 'task', 'task_revision', 'data_revision', 'models',
    'task_options', 'generation', 'engine_options',
)
NATIVE_CONFIG_KEYS = ('inspect_config', 'helm_config')
#: Legacy runtime-result slots. They remain empty in declared node config;
#: generated jobs fill native facts only after execution begins.
COMPUTED_KEYS = ('measurement_identity', 'import_identity', 'endpoint_provenance')
DRY_RUN_IDENTITY = 'unresolved-dry-run'  # compatibility constant; no longer used in planning
EVALUATION_SCHEMA = 'magnet-aiq-evals-node/2'


def missing_request_keys(config: dict[str, Any]) -> list[str]:
    if any(config.get(key) is not None for key in NATIVE_CONFIG_KEYS):
        return []
    return [key for key in ('engine', 'task', 'models') if config.get(key) in (None, '', [])]


def build_request_dict(config: dict[str, Any]) -> dict[str, Any]:
    """The ``EvaluationRequest`` a node config describes (no engine import)."""
    native_keys = [key for key in NATIVE_CONFIG_KEYS if config.get(key) is not None]
    if len(native_keys) > 1:
        raise ValueError('EvaluationNode accepts one native evaluation configuration per request')
    if native_keys:
        native_key = native_keys[0]
        request = {key: config[key] for key in REQUEST_KEYS if config.get(key) is not None}
        request[native_key] = _decode_mapping(config[native_key], native_key)
        if isinstance(request.get('models'), str):
            request['models'] = json.loads(request['models'])
        if isinstance(request.get('models'), list):
            request['models'] = [{'role': 'primary', **model} for model in request['models']]
        return request
    missing = missing_request_keys(config)
    if missing:
        raise ValueError(f'EvaluationNode needs {missing}')
    models = config['models']
    if isinstance(models, str):
        models = json.loads(models)
    request = {
        'schema_version': 1,
        'engine': config['engine'],
        'task': config['task'],
        'task_revision': config.get('task_revision'),
        'data_revision': config.get('data_revision'),
        'models': [
            {
                'role': model.get('role', 'primary'),
                'model': model['model'],
                'provider': model.get('provider'),
                'revision': model.get('revision'),
                'cache_token': model.get('cache_token'),
                'provider_options': dict(model.get('provider_options') or {}),
                **({'identity_unknown_reasons': list(model['identity_unknown_reasons'])}
                   if model.get('identity_unknown_reasons') else {}),
            }
            for model in models
        ],
        'task_options': dict(config.get('task_options') or {}),
        'generation': dict(config.get('generation') or {}),
        'engine_options': dict(config.get('engine_options') or {}),
    }
    from magnet.backends.aiq_evals.serving import bind_provenance

    return bind_provenance(request, config.get('endpoint_provenance') or {})


def selector_value(select: Any) -> dict[str, Any] | None:
    """A recipe/matrix ``select`` value (mapping or JSON text) as a mapping."""
    if select in (None, ''):
        return None
    if isinstance(select, str):
        select = json.loads(select)
    if not isinstance(select, dict):
        raise ValueError(f'EvaluationNode select must be a mapping; got {select!r}')
    return select


def lease_endpoint_var(alias: str) -> str:
    """The variable infer-stack exports with an alias's served model name."""
    import re

    return 'INFER_STACK_ENDPOINT_' + re.sub(r'[^A-Z0-9]+', '_', alias.upper()).strip('_')


def _decode_mapping(value: Any, name: str) -> dict[str, Any]:
    """A mapping parameter given as a mapping or JSON text (e.g. from a matrix)."""
    if value in (None, ''):
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError(f'EvaluationNode {name} must be a mapping; got {value!r}')
    return value


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {'1', 'true', 'yes'}


@contextlib.contextmanager
def preflight_scope(enabled: bool):
    """Compatibility context; scheduling never resolves native requests."""
    # Compatibility only: native work belongs to generated commands.
    yield



class PreflightError(RuntimeError):
    """Preflight resolution of an EvaluationNode failed."""


#: Default bound on one preflight resolution. Resolution imports task code,
#: which can hang; scheduling must not.
DEFAULT_PREFLIGHT_TIMEOUT = 900.0


def run_preflight(command: str, timeout: float | None = DEFAULT_PREFLIGHT_TIMEOUT) -> dict[str, Any]:
    """Execute a native resolver from a running job (legacy helper name).

    The command runs in its own process group. On timeout the group gets
    SIGTERM (which ``docker run`` forwards to its container) and then SIGKILL,
    and :class:`PreflightError` is raised.
    """
    import signal

    proc = subprocess.Popen(
        ['bash', '-c', command], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=(os.name == 'posix'),
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        for sig, grace in ((signal.SIGTERM, 10.0), (signal.SIGKILL, None)):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                proc.communicate(timeout=grace)
                break
            except subprocess.TimeoutExpired:
                continue
        proc.wait()
        raise PreflightError(
            f'EvaluationNode preflight resolution timed out after {timeout} s '
            f'(perf_params.preflight_timeout_seconds)\ncommand: {command}'
        ) from None
    lines = [line for line in stdout.splitlines() if line.strip()]
    if proc.returncode != 0 or not lines:
        detail = (stderr or stdout).strip()[-4000:]
        raise PreflightError(
            f'EvaluationNode preflight resolution failed (exit {proc.returncode}): {detail}\n'
            f'command: {command}'
        )
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as ex:
        raise PreflightError(f'preflight printed no resolution: {lines[-1]!r}') from ex
    return payload


class EvaluationNode(MagnetProcessNode):
    """Invoke one ``magnet_evals`` evaluation request as a kwdagger node."""

    name = 'evaluate'
    executable = 'python -m magnet.backends.aiq_evals.cli.run_node'
    resolve_executable = 'python -m magnet.backends.aiq_evals.cli.resolve_node'

    algo_params = {
        'engine': None,
        'task': None,
        'task_revision': None,
        'data_revision': None,
        'models': None,
        'task_options': None,
        'generation': None,
        'engine_options': None,
        'inspect_config': None,
        'helm_config': None,
        'expected_serving_digests': None,
        # Native artifacts to import instead of executing. Their content
        # identity (``import_identity``) is part of the node identity.
        'import_source': None,
        # MAGNET evidence projection. Changing these reruns this cheap node but
        # reuses the native evaluation from the aiq-magnet-evals store.
        'select': None,
        'coverage_policy': 'complete',
        # Legacy slots kept empty in planning (see COMPUTED_KEYS).
        'measurement_identity': None,
        'import_identity': None,
        'endpoint_provenance': None,
    }
    perf_params = {
        # Shared content-addressed aiq-magnet-evals store; default under the kwdagger root.
        'store_dpath': None,
        # Engine worker interpreter (engines stay out of MAGNET's environment).
        'worker_python': None,
        'timeout_seconds': None,
        # Bound on execution-time request resolution (seconds); None disables it.
        'preflight_timeout_seconds': DEFAULT_PREFLIGHT_TIMEOUT,
        'allow_external_symlinks': False,
        # infer-stack catalog alias to lease for the primary model (M8). Operational:
        # the model binding's revision/cache_token is the identity, not the lease.
        'endpoint': None,
        # Leases for other model roles, {role: alias} (e.g. a separately leased
        # grader). Supported where the engine accepts per-role endpoints (Inspect).
        'endpoints': None,
        'verify_serving_provenance': True,
    }
    endpoint_params = ('endpoint', 'endpoints')  # see lease_roles()
    #: kwdagger's resolved-row cache is keyed on evaluation.json's mtime, so it
    #: would keep serving a row after the run it came from changed. Rows are
    #: recomputed from the validated run instead (see MAGNET's row loader).
    cache_result_rows = False
    in_paths: set[str] = set()
    out_paths = {'out_dpath': '.', 'evaluation_fname': 'evaluation.json'}
    primary_out_key = 'evaluation_fname'

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # A recipe's algo_params/perf_params supply values; they must extend,
        # not replace, the parameters this class declares.
        supplied = dict(kwargs.get('algo_params') or {})
        declared = type(self).algo_params
        configured = sorted(
            key for key in COMPUTED_KEYS if key in supplied and supplied[key] != declared[key]
        )
        if configured:
            raise ValueError(
                f'EvaluationNode parameters {configured} are computed at runtime '
                'and cannot be set by a recipe'
            )
        for key in ('algo_params', 'perf_params'):
            if kwargs.get(key) is not None:
                kwargs[key] = {**getattr(type(self), key), **dict(kwargs[key])}
        super().__init__(*args, **kwargs)

    def _final(self) -> dict[str, Any]:
        """``final_config`` as a plain mapping (the lease mixin types it optional)."""
        return dict(self.final_config or {})

    def _setting(self, key: str) -> Any:
        # Read perf settings without recursing through final_config.
        value = self.config.get(key)
        return self.perf_params.get(key) if value is None else value

    def lease_roles(self) -> dict[str, str]:
        """``{model role: infer-stack alias}`` this node leases, if any."""
        # Raw settings, not final_config: the container wrapper asks for these
        # while kwdagger is still finalizing declared configuration.
        endpoint = self._setting('endpoint')
        roles = {'primary': str(endpoint)} if endpoint else {}
        for role, alias in _decode_mapping(self._setting('endpoints'), 'endpoints').items():
            roles.setdefault(str(role), str(alias))
        return {role: alias for role, alias in roles.items() if alias.strip()}

    def resolve_lease_endpoints(self) -> list[str]:
        """Every alias this node leases, deduplicated in role order."""
        return list(dict.fromkeys(self.lease_roles().values()))

    @property
    def container_runtime_env(self) -> tuple[str, ...]:  # ty: ignore[incompatible-property-override]
        """Lease variables forwarded (by name, at run time) into the container.

        Besides the base URL and key, ``run_node`` needs each leased alias's
        ``INFER_STACK_ENDPOINT_<SLUG>`` to verify that the lease serves the
        model the measurement names; without it a container could not check.
        """
        from magnet.containers import ContainerCapability

        return (
            *ContainerCapability.container_runtime_env,
            'INFER_STACK_ENDPOINT_DESCRIPTOR', 'INFER_STACK_LEASE_ID',
            *(lease_endpoint_var(alias) for alias in self.resolve_lease_endpoints()),
        )

    container_runtime_files = ('INFER_STACK_ENDPOINT_DESCRIPTOR',)

    def _import_source(self, config: dict[str, Any]) -> str | None:
        source = config.get('import_source')
        # Relative to where the schedule is compiled, not the node's directory.
        return None if source in (None, '') else os.path.abspath(str(source))

    @property
    def final_algo_config(self) -> Any:  # ty: ignore[incompatible-property-override]
        """Declared parameters only; native facts are resolved by the command."""
        config = type(super().final_algo_config)(super().final_algo_config)
        self._check_static(config)
        # Keep existing scheduler IDs for requests predating helm_config.
        if config.get('helm_config') is None:
            config.pop('helm_config', None)
        config['measurement_identity'] = None
        config['import_identity'] = None
        config['endpoint_provenance'] = None
        return config

    def _check_static(self, config: Any) -> None:
        """Selector and policy errors surface while compiling, even in a dry run."""
        from magnet.backends.aiq_evals.projection import (
            COVERAGE_POLICIES,
            normalize_selector,
        )

        normalize_selector(selector_value(config.get('select')))
        policy = config.get('coverage_policy') or 'complete'
        if policy not in COVERAGE_POLICIES:
            raise ValueError(f'EvaluationNode coverage_policy must be one of {COVERAGE_POLICIES}; got {policy!r}')
        expected = _decode_mapping(config.get('expected_serving_digests'), 'expected_serving_digests')
        if expected and (config.get('import_source') or not _truthy(self._setting('verify_serving_provenance'))
                         or not expected.keys() <= self.lease_roles().keys()):
            raise ValueError('expected_serving_digests requires verified endpoint aliases for the named roles')

    def preflight_command(self, config: Any, *, runtime_request_file: str | None = None) -> str:
        """Render the execution-time resolver; construction never runs it."""
        args = {'request': json.dumps(build_request_dict(dict(config)), sort_keys=True)}
        if runtime_request_file is not None:
            args['runtime_request_file'] = runtime_request_file
        worker = self._setting('worker_python')
        if worker not in (None, ''):
            args['worker_python'] = worker
        source = self._import_source(dict(config))
        if source is not None:
            args['import_source'] = source
            if _truthy(self._setting('allow_external_symlinks')):
                args['allow_external_symlinks'] = 'True'
        argstr = ' '.join(f'--{key}={shlex.quote(str(value))}' for key, value in args.items())
        return self._wrap_interpreter(f'{self.resolve_executable} {argstr}')

    def _store_dpath(self) -> str:
        # Absolute, so the command (and invoke.sh) name the store unambiguously.
        store = self._final().get('store_dpath')
        if store:
            return os.path.abspath(str(store))
        root = getattr(self, 'root_dpath', None) or '.'
        return os.path.abspath(str(Path(root) / '_aiq_evals_store'))

    @property
    def command(self) -> str:
        config = self._final()
        if missing_request_keys(config):
            # kwdagger renders unconfigured nodes (e.g. when printing the graph).
            request_text = '<unconfigured: needs engine/task/models>'
        else:
            request_text = json.dumps(build_request_dict(config), sort_keys=True)
        args = {
            'request': request_text,
            'store_dpath': self._store_dpath(),
            'out_dpath': config.get('out_dpath', '.'),
            'evaluation_fname': config.get('evaluation_fname', 'evaluation.json'),
            'coverage_policy': config.get('coverage_policy') or 'complete',
        }
        for key in COMPUTED_KEYS:
            if config.get(key) not in (None, ''):
                args[key] = (json.dumps(config[key], sort_keys=True)
                             if key == 'endpoint_provenance' else config[key])
        select = selector_value(config.get('select'))
        if select is not None:
            args['select'] = json.dumps(select, sort_keys=True)
        for key in ('worker_python', 'timeout_seconds'):
            if config.get(key) not in (None, ''):
                args[key] = config[key]
        source = self._import_source(config)
        if source is not None:
            args['import_source'] = source
        if _truthy(config.get('allow_external_symlinks')):
            args['allow_external_symlinks'] = 'True'
        roles = self.lease_roles()
        if roles:
            args['endpoints'] = json.dumps(roles, sort_keys=True)
        if config.get('expected_serving_digests') is not None:
            args['expected_serving_digests'] = json.dumps(
                _decode_mapping(config['expected_serving_digests'], 'expected_serving_digests'),
                sort_keys=True,
            )
        args['verify_serving_provenance'] = str(_truthy(config.get('verify_serving_provenance', True)))

        def render(extra: dict[str, str]) -> str:
            argstr = ' \\\n    '.join(
                f'--{key}={shlex.quote(str(value))}' for key, value in {**args, **extra}.items()
            )
            return f'{self.executable} \\\n    {argstr}'

        if source is not None or not (self.leasing_is_enabled() and roles):
            # No lease: an import runs no model.
            return self._wrap_interpreter(render({}))
        # Whether a lease is needed is decided when the node runs, under the
        # store's acquisition lock (M8): a gate on the host re-checks for a
        # stored run and only then starts the leased child (lease, container,
        # run_node). Concurrent nodes for one measurement therefore start one
        # lease, and a run that vanished after scheduling is still leased.
        from magnet.containers import host_interpreter

        runtime_file = str(Path(str(config.get('out_dpath', '.'))) / 'runtime_request.json')
        args['runtime_request_file'] = runtime_file
        child = self.wrap_with_lease(self._wrap_interpreter(render({'lock_held': 'True'})))
        gate_args = {'leased_command': child}
        if not missing_request_keys(config):
            # This string runs only when the gate executes, in the same
            # target host/container wrapper as evaluation, before any lease.
            gate_args['resolve_command'] = self.preflight_command(config, runtime_request_file=runtime_file)
            timeout = self._setting('preflight_timeout_seconds')
            if timeout not in (None, ''):
                gate_args['resolve_timeout'] = str(timeout)
        return host_interpreter(render(gate_args))

    def expected_evaluation(self) -> dict[str, Any]:
        """What this node's ``evaluation.json`` must record to count as done."""
        from magnet.backends.aiq_evals.projection import normalize_selector

        config = self._final()

        expected: dict[str, Any] = {
            'select': normalize_selector(selector_value(config.get('select'))),
            'coverage_policy': config.get('coverage_policy') or 'complete',
        }
        if config.get('endpoint_provenance'):
            expected['endpoint_provenance'] = config['endpoint_provenance']
        digest = str(config.get('measurement_identity') or '')
        if len(digest) == 64:
            expected['measurement_identity'] = digest
        if config.get('import_identity'):
            expected['import_identity'] = config['import_identity']
        return expected

    # Inherit kwdagger's cheap output-existence checks. Native resolution and
    # artifact validation are execution/readout work, never completion guards.

    def _wrap_interpreter(self, command: str) -> str:
        if self.containerization_is_enabled():
            return self.wrap_with_container(command)
        from magnet.containers import host_interpreter

        return host_interpreter(command)

    def load_result(self, node_dpath: Any) -> Any:
        return load_evaluation_row(self, node_dpath)


class InvalidEvaluation(ValueError):
    """An ``evaluation.json`` no longer matches the run it references."""


def validated_run(fpath: str | os.PathLike[str]) -> tuple[dict[str, Any], Any]:
    """Load ``evaluation.json`` and the run it references, or raise.

    The run must load with full checksum verification, be complete and
    succeeded, and match every identity the node recorded: measurement,
    normalized artifact, and (for imports) native content.
    """
    from magnet_evals import load_run

    fpath = Path(fpath)
    try:
        summary = json.loads(fpath.read_text())
    except (OSError, json.JSONDecodeError) as ex:
        raise InvalidEvaluation(f'unreadable {fpath}: {ex}') from ex
    if summary.get('schema') != EVALUATION_SCHEMA:
        raise InvalidEvaluation(f'{fpath} has schema {summary.get("schema")!r}; expected {EVALUATION_SCHEMA}')
    try:
        run = load_run(summary['run_path'])
    except Exception as ex:
        raise InvalidEvaluation(f'referenced run does not validate: {ex}') from ex
    if not (run.complete and run.result.status == 'succeeded'):
        raise InvalidEvaluation('referenced run is not a complete, succeeded run')
    if run.resolved.identity.digest != summary['measurement_identity']['digest']:
        raise InvalidEvaluation('referenced run has a different measurement identity')
    if run.manifest.get('normalized_artifact_identity') != summary.get('normalized_artifact_identity'):
        raise InvalidEvaluation('referenced run has a different normalized artifact identity')
    if summary.get('import_identity') and run.manifest.get('native_artifact_identity') != summary['import_identity']:
        raise InvalidEvaluation('referenced run holds different imported native content')
    return summary, run


def evaluation_is_valid(fpath: Path, expected: dict[str, Any] | None = None) -> bool:
    """Whether ``evaluation.json`` references a valid run, as ``expected``.

    ``expected`` (from :meth:`EvaluationNode.expected_evaluation`) pins the
    projection (selector, coverage policy) and legacy identities for explicit
    validation. This helper is not used by new scheduling completion checks.
    """
    if not Path(fpath).is_file():
        return False
    try:
        summary, _ = validated_run(fpath)
    except (InvalidEvaluation, KeyError, TypeError):
        return False
    return _matches_expected(summary, dict(expected or {})) is None




RUN_NODE_MODULE = 'magnet.backends.aiq_evals.cli.run_node'
CHECK_DONE_MODULE = 'magnet.backends.aiq_evals.cli.check_done'


def scheduled_record(node_dpath: Any) -> dict[str, Any] | None:
    """What kwdagger scheduled an EvaluationNode directory with (its ``invoke.sh``).

    Returns ``expected`` (the declared selector/policy and any legacy pinned
    identities), ``request``, and the store the node acquires from
    (``store``, mapped onto this directory's tree), or ``None`` without a
    usable record. See :mod:`magnet.backends.aiq_evals.scheduled`.
    """
    from magnet.backends.aiq_evals.scheduled import invocation_args, localize

    args = invocation_args(node_dpath)
    run_args, done_args = args.get(RUN_NODE_MODULE), args.get(CHECK_DONE_MODULE)
    if not run_args:
        return None
    try:
        if done_args and 'expected' in done_args:
            expected = json.loads(done_args['expected'])  # legacy invocation
        else:
            from magnet.backends.aiq_evals.projection import normalize_selector

            expected = {
                'select': normalize_selector(json.loads(run_args['select']) if run_args.get('select') else None),
                'coverage_policy': run_args.get('coverage_policy') or 'complete',
            }
            for key in COMPUTED_KEYS:
                value = run_args.get(key)
                if value:
                    expected[key] = json.loads(value) if key == 'endpoint_provenance' else value
        record: dict[str, Any] = {'expected': expected, 'request': json.loads(run_args['request'])}
        if run_args.get('expected_serving_digests'):
            record['expected_serving_digests'] = json.loads(run_args['expected_serving_digests'])
    except (KeyError, json.JSONDecodeError):
        return None
    if 'store_dpath' in run_args and 'out_dpath' in run_args:
        record['store'] = localize(run_args['store_dpath'], run_args['out_dpath'], node_dpath)
    return record


def _matches_expected(summary: dict[str, Any], expected: dict[str, Any]) -> str | None:
    """The first recorded field that differs from ``expected``, or ``None``."""
    for key, value in expected.items():
        recorded = summary.get(key)
        if key == 'measurement_identity':
            recorded = (recorded or {}).get('digest')
        if recorded != value:
            return key
    return None


def check_scheduled(summary: dict[str, Any], run: Any, record: dict[str, Any] | None) -> None:
    """Raise unless ``evaluation.json`` and its run match the scheduled record.

    Pins the projection (selector, coverage policy), identities, and request
    to what kwdagger scheduled, so neither an edited ``evaluation.json`` nor one
    that points at a run of a different request changes the evidence.
    """
    from magnet_evals import EvaluationRequest

    if record is None:
        raise InvalidEvaluation('no scheduling record (invoke.sh) for this node')
    mismatch = _matches_expected(summary, record['expected'])
    if mismatch is not None:
        raise InvalidEvaluation(f'recorded {mismatch} differs from what was scheduled')
    _check_acquisition_slot(summary, record)
    if 'request' in record:
        scheduled = EvaluationRequest.from_dict(record['request']).to_dict()
        declared = summary.get('declared_request', summary.get('request')) or {}
        if EvaluationRequest.from_dict(declared).to_dict() != scheduled:
            raise InvalidEvaluation('recorded request differs from the scheduled request')
        # A reusable run is the scheduled measurement when its validated
        # identity and acquisition slot are (checked above): it may have been
        # computed with other operational fields (endpoint URL, credential
        # names), which do not enter identity. A non-reusable run belongs to
        # this node alone, so its request must be exactly the scheduled one.
        if 'declared_request' in summary:
            from magnet.backends.aiq_evals.serving import bind_provenance, verify_expected_digests

            provenance = summary.get('endpoint_provenance') or {}
            verify_expected_digests(provenance, record.get('expected_serving_digests') or {})
            actual = bind_provenance(scheduled, provenance)
            if EvaluationRequest.from_dict(summary.get('request') or {}).to_dict() != actual:
                raise InvalidEvaluation('runtime request differs from declared work and serving facts')
            if not run.resolved.identity.reusable and run.resolved.request.to_dict() != actual:
                raise InvalidEvaluation('referenced run was computed for a different request')
        elif not record['expected'].get('measurement_identity') and run.resolved.request.to_dict() != scheduled:
            raise InvalidEvaluation('referenced run was computed for a different request')


def _check_acquisition_slot(summary: dict[str, Any], record: dict[str, Any]) -> None:
    """The run must be the one ``ensure`` returns for the scheduled acquisition.

    A measurement can have many valid bundles (earlier attempts, imports of
    other native content), so ``evaluation.json`` may not choose among them:
    a reusable execution resolves to the store's canonical run, an explicit
    import to the slot of the scheduled native content, and a non-reusable
    identity to an unkeyed attempt of the scheduled store.
    """
    from magnet_evals.store import ResultStore

    from magnet.backends.aiq_evals.scheduled import same_path

    store_root = record.get('store')
    if store_root is None:
        raise InvalidEvaluation('scheduling record names no result store')
    store = ResultStore(store_root)
    expected = record['expected']
    digest = expected.get('measurement_identity')
    import_identity = expected.get('import_identity')
    if 'declared_request' in summary:
        observed = summary.get('measurement_identity') or {}
        digest = observed.get('digest') if observed.get('reusable') else None
        import_identity = summary.get('import_identity')
    run_path = Path(str(summary.get('run_path')))
    if digest and import_identity:
        slot = store.import_path(digest, import_identity)
    elif digest:
        slot = store.run_path(digest)
    else:
        unkeyed = (store.root / 'attempts' / '_unkeyed').resolve()
        if run_path.resolve().parent != unkeyed:
            raise InvalidEvaluation('run is not an unkeyed attempt of the scheduled store')
        return
    if not same_path(run_path, slot):
        raise InvalidEvaluation('run is not the acquisition slot the node was scheduled for')


def load_evidence(fpath: str | os.PathLike[str]) -> tuple[dict[str, Any], Any]:
    """``(summary, evidence view)`` of a node, recomputed from its validated run (M4).

    Raises :class:`InvalidEvaluation` unless the run validates and it, and the
    recorded projection, match the node's scheduling record (``invoke.sh``).
    """
    from magnet.backends.aiq_evals.projection import evidence_view

    summary, run = validated_run(fpath)
    check_scheduled(summary, run, scheduled_record(Path(fpath).parent))
    view = evidence_view(run, summary.get('select'), summary.get('coverage_policy') or 'complete')
    return {
        **summary,
        'model_bindings': [
            {'role': model.role, 'model': model.model,
             'provider': model.provider, 'revision': model.revision}
            for model in run.resolved.request.models
        ],
        'serving_configuration': run.resolved.resolved_facts.get('serving_configuration', {}),
        'model_configuration': run.resolved.resolved_facts.get('model_configuration', {}),
    }, view


def _invalid_row(summary: dict[str, Any], reason: str) -> dict[str, Any]:
    """An ineligible row for a node whose run no longer validates.

    The artifact exists, so the row is reported (and the claim sees why it has
    no score) instead of aborting aggregation for every other node.
    """
    identity = summary.get('measurement_identity') or {}
    return {
        'eligible': False,
        'ineligible_reasons': f'invalid evaluation: {reason}',
        'run_status': 'invalid',
        'engine': (summary.get('request') or {}).get('engine'),
        'measurement_identity': identity.get('digest') if isinstance(identity, dict) else None,
        'run_path': summary.get('run_path'),
        'action': summary.get('action'),
        'import_identity': summary.get('import_identity'),
    }


def load_evaluation_row(node: Any, node_dpath: Any) -> Any:
    """One flat row: ``metrics.<node>.*`` recomputed from the validated run (M5)."""
    from kwdagger.utils import util_dotdict

    from magnet.backends.aiq_evals.projection import flat_metrics, flat_model_configuration

    fpath = Path(node_dpath) / node.out_paths[node.primary_out_key]
    try:
        summary = json.loads(fpath.read_text())
    except (OSError, json.JSONDecodeError) as ex:
        summary, metrics = {}, _invalid_row({}, f'unreadable {fpath.name}: {ex}')
    else:
        try:
            summary, view = load_evidence(fpath)
        except (InvalidEvaluation, KeyError, TypeError, ValueError) as ex:
            metrics = _invalid_row(summary, str(ex))
        else:
            metrics = flat_metrics(view.to_dict())
            metrics.update(flat_model_configuration(summary['model_configuration'], view.selected))
            metrics['action'] = summary['action']
            metrics['import_identity'] = summary.get('import_identity')
            for binding in summary['model_bindings']:
                for key in ('model', 'provider', 'revision'):
                    metrics[f"models.{binding['role']}.binding.{key}"] = binding[key]
            for stage in ('resolved', 'assigned'):
                facts = summary['serving_configuration'].get(stage) or {}
                for role, provenance in facts.items():
                    payload = provenance['payload']
                    prefix = f'models.{role}.serving.{stage}'
                    for key in ('engine', 'model_ref', 'revision', 'quantization', 'dtype'):
                        metrics[f'{prefix}.{key}'] = payload.get(key)
                    metrics[f'{prefix}.kv_cache_dtype'] = (
                        provenance.get('configured') or {}
                    ).get('kv_cache_dtype')
    flat = util_dotdict.DotDict({f'metrics.{key}': value for key, value in metrics.items()})
    return flat.insert_prefix(node.name, index=1)
