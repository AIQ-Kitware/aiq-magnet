"""kwdagger node command: obtain one evaluation through ``magnet_evals.ensure``.

Usage (rendered by :class:`magnet.backends.aiq_evals.EvaluationNode`)::

    python -m magnet.backends.aiq_evals.cli.run_node \\
        --request '<EvaluationRequest JSON>' --store_dpath DIR --out_dpath . \\
        [--select '<selector JSON>'] [--coverage_policy complete|any] \\
        [--worker_python PY] [--timeout_seconds S] [--import_source PATH] \\
        [--measurement_identity DIGEST] [--import_identity DIGEST]

Writes ``evaluation.json`` (the node's primary output) only when the native run
succeeded, so kwdagger never mistakes a failed attempt for a finished node and
reruns it next time. Failed attempts are still recorded in the aiq-magnet-evals
store and summarized in ``attempt_summary.json``; the exit status is 2.

``evaluation.json`` references the run (path and identities) and records how
to project it (selector, coverage policy). It stores no claim-facing values:
loaders recompute the evidence from the validated run (plan M4).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import kwconf


class RunNodeCLI(kwconf.Config):
    """Obtain one evaluation through magnet_evals.ensure for an EvaluationNode."""

    __prog__ = 'python -m magnet.backends.aiq_evals.cli.run_node'

    request = kwconf.Value(None, required=True, parser=str, help='EvaluationRequest as JSON')
    store_dpath = kwconf.Value(None, required=True, parser=str, help='aiq-magnet-evals result store')
    out_dpath = kwconf.Value('.', parser=str, help='node output directory')
    evaluation_fname = kwconf.Value('evaluation.json', parser=str, help='primary output file')
    select = kwconf.Value(None, parser=str, help='evidence selector JSON')
    coverage_policy = kwconf.Value('complete', parser=str, help='complete or any')
    worker_python = kwconf.Value(None, parser=str, help='engine worker interpreter')
    timeout_seconds = kwconf.Value(None, type=float, help='execution timeout')
    import_source = kwconf.Value(None, parser=str, help='native artifacts to import')
    allow_external_symlinks = kwconf.Value(False, isflag=True, help='follow links out of the import source')
    measurement_identity = kwconf.Value(None, parser=str, help='preflight measurement digest')
    import_identity = kwconf.Value(None, parser=str, help='preflight native content identity')
    endpoint_provenance = kwconf.Value(None, parser=str, help='scheduled scientific serving facts by role')
    expected_serving_digests = kwconf.Value(None, parser=str, help='declared serving digests by model role')
    runtime_request_file = kwconf.Value(None, parser=str, help='execution-time request handoff file')
    verify_serving_provenance = kwconf.Value(True, isflag=True, help='bind serving facts when the command executes')
    endpoint = kwconf.Value(None, parser=str, help='leased infer-stack alias (primary model)')
    endpoints = kwconf.Value(None, parser=str, help='leased aliases by model role, JSON {role: alias}')
    leased_command = kwconf.Value(
        None, parser=str, help='gate mode: run this leased child only if the store lacks the run',
    )
    lock_held = kwconf.Value(False, isflag=True, help='the scheduling gate holds the acquisition lock')
    resolve_command = kwconf.Value(
        None, parser=str, help='gate mode: resolve_node command (preflight wrapper) run before reusing',
    )
    resolve_timeout = kwconf.Value(None, type=float, help='gate mode: bound on that resolution (seconds)')


def lease_runtime(endpoints: dict | str | None, request: dict, environ=None) -> tuple[dict, dict]:
    """Operational bindings for a node running inside ``infer-stack run`` (M8).

    ``endpoints`` maps model roles to leased infer-stack aliases (a bare string
    means the primary role). Returns ``(model_endpoints, env)``: the lease's
    base URL for each leased role and the lease's API key as a runtime secret.
    Neither is hashed or persisted. One lease serves every alias behind one
    OpenAI-compatible base URL; infer-stack exports each alias's served model
    name as ``INFER_STACK_ENDPOINT_<SLUG>``. The request must bind each leased
    role to that name, because silently changing the model would change what
    is measured.
    """
    import os

    from magnet.backends.aiq_evals.pipeline import lease_endpoint_var

    if isinstance(endpoints, str):
        endpoints = {'primary': endpoints}
    endpoints = {str(role): str(alias) for role, alias in dict(endpoints or {}).items() if alias}
    if not endpoints:
        return {}, {}
    environ = os.environ if environ is None else environ
    base_url = environ.get('OPENAI_BASE_URL')
    if not base_url:
        raise SystemExit(f'endpoints {endpoints} are set but no lease is active (OPENAI_BASE_URL unset)')
    bindings = {m.get('role', 'primary'): m for m in request['models']}
    for role, alias in endpoints.items():
        if role not in bindings:
            raise SystemExit(f'leased endpoint {alias!r} is for role {role!r}, which the request does not bind')
        served = environ.get(lease_endpoint_var(alias))
        if served is None:
            # A lease always exports it; missing means it was not forwarded
            # (e.g. into a container), and then nothing can be verified.
            raise SystemExit(
                f'the lease exports no {lease_endpoint_var(alias)} for endpoint {alias!r}; '
                'cannot verify which model it serves'
            )
        if bindings[role]['model'] != served:
            raise SystemExit(
                f'leased endpoint {alias!r} serves {served!r} but the request binds role '
                f'{role!r} to {bindings[role]["model"]!r}; set the model binding to the served name'
            )
    env = {'OPENAI_API_KEY': environ['OPENAI_API_KEY']} if environ.get('OPENAI_API_KEY') else {}
    return {role: base_url for role in endpoints}, env


def _truthy(value) -> bool:
    return str(value).strip().lower() in {'1', 'true', 'yes'}


def _write_evaluation(args, out_dpath: Path, summary: dict) -> None:
    if args.endpoint_provenance:
        summary = dict(summary, endpoint_provenance=json.loads(args.endpoint_provenance))
    fpath = Path(args.evaluation_fname)
    if fpath.parent == Path('.'):
        # A bare name lives in the node directory; kwdagger passes a full path.
        fpath = out_dpath / fpath
    tmp = fpath.with_suffix('.tmp')
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    tmp.replace(fpath)  # the primary output appears atomically


def _prepare_runtime_request(args) -> dict:
    """Bind runtime facts on the execution host, then resolve in its worker.

    The handoff is in the node output directory, already shared with container
    workers. The planning machine only renders its path; it never opens it.
    """
    from magnet_evals import EvaluationRequest
    from magnet.backends.aiq_evals.pipeline import run_preflight
    from magnet.backends.aiq_evals.serving import (
        bind_provenance,
        catalog_provenance,
        verify_expected_digests,
    )

    declared = json.loads(args.request)
    roles = json.loads(args.endpoints) if args.endpoints else {'primary': args.endpoint}
    provenance = catalog_provenance(roles) if _truthy(args.verify_serving_provenance) else {}
    verify_expected_digests(provenance, json.loads(args.expected_serving_digests or '{}'))
    request = EvaluationRequest.from_dict(declared).to_dict()
    payload = {'request': bind_provenance(request, provenance),
               'declared_request': declared, 'endpoint_provenance': provenance}
    path = Path(args.runtime_request_file)
    path.parent.mkdir(parents=True, exist_ok=True)

    def publish():
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(payload, sort_keys=True) + '\n')
        temporary.replace(path)

    publish()
    resolution = run_preflight(args.resolve_command, args.resolve_timeout)
    payload.update(resolution)
    publish()
    return payload


def _apply_runtime_request(args, payload: dict) -> None:
    args.request = json.dumps(payload['request'])
    args.endpoint_provenance = json.dumps(payload['endpoint_provenance'])
    identity = payload['measurement_identity']
    args.measurement_identity = identity['digest'] if identity['reusable'] else 'unresolved-runtime'
    args.import_identity = payload.get('import_identity')


def gate(args, out_dpath: Path) -> int:
    """Resolve on the execution host and reuse or acquire the native result.

    New commands first bind current serving facts and resolve through their
    target-context command. They then take the native measurement's store lock.
    A cached measurement is published without a model lease; otherwise the
    leased child runs under that lock. Legacy commands with pinned identities
    retain their runtime drift check. No part of this runs during planning.
    """
    import asyncio
    import os
    import signal
    import subprocess

    from magnet_evals import EvaluationRequest, load_run
    from magnet_evals.store import ResultStore

    from magnet.backends.aiq_evals.pipeline import EVALUATION_SCHEMA, PreflightError
    from magnet.backends.aiq_evals.projection import normalize_selector

    declared_request = json.loads(args.request)
    if args.runtime_request_file:
        try:
            _apply_runtime_request(args, _prepare_runtime_request(args))
        except (OSError, ValueError, PreflightError, subprocess.TimeoutExpired) as ex:
            return _reschedule(out_dpath, {'status': 'not-run'}, [str(ex)])
    request = EvaluationRequest.from_dict(json.loads(args.request))
    from magnet.backends.aiq_evals.serving import verify_catalog

    try:
        if not args.runtime_request_file:
            verify_catalog(json.loads(args.endpoints) if args.endpoints else {'primary': args.endpoint},
                           json.loads(args.endpoint_provenance) if args.endpoint_provenance else {})
    except (OSError, ValueError, subprocess.TimeoutExpired) as ex:
        return _reschedule(out_dpath, {'status': 'not-run'}, [str(ex)])
    digest = args.measurement_identity or ''
    store = ResultStore(args.store_dpath)

    def stored_run():
        try:
            run = load_run(store.run_path(digest))
        except Exception:
            return None
        # The measurement identity decides reuse; the stored run's request may
        # differ in operational fields (endpoint URL, credential names).
        ok = (run.complete and run.result.status == 'succeeded' and run.manifest.get('reusable')
              and run.resolved.identity.digest == digest)
        return run if ok else None

    async def run_child() -> int:
        proc = await asyncio.create_subprocess_exec(
            'bash', '-c', args.leased_command, start_new_session=(os.name == 'posix'))
        try:
            return await proc.wait()
        except BaseException:
            for sig, grace in ((signal.SIGTERM, 30), (signal.SIGKILL, None)):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    await asyncio.wait_for(proc.wait(), timeout=grace)
                    break
                except TimeoutError:
                    continue
            raise

    def current_identity_changes() -> list[str]:
        """Resolve now, where preflight did, and compare with the schedule."""
        from magnet.backends.aiq_evals.pipeline import (
            PreflightError,
            run_preflight,
        )

        if args.runtime_request_file:
            # This invocation just resolved the current request before lookup.
            return []
        if not args.resolve_command:
            return ['no resolve command: cannot confirm the scheduled identity still holds']
        try:
            resolution = run_preflight(args.resolve_command, args.resolve_timeout)
        except PreflightError as ex:
            return [f'resolution failed: {ex}']
        identity = resolution['measurement_identity']
        now = identity['digest'] if identity['reusable'] else 'unresolved'
        return [] if now == digest else [f'measurement identity: preflight {digest}, now {now}']

    if len(digest) != 64:
        return asyncio.run(run_child())

    async def acquire() -> int:
        async with store.acquisition_lock(digest) as lock:
            run = stored_run()
            if run is None:
                # The child re-resolves before executing (main()).
                return await run_child()
            stale = await asyncio.to_thread(current_identity_changes)
            if stale:
                return _reschedule(out_dpath, {
                    'schema': EVALUATION_SCHEMA, 'status': 'not-run', 'request': request.to_dict(),
                    'preflight_identity': args.measurement_identity,
                }, stale)
            _write_evaluation(args, out_dpath, {
                'schema': EVALUATION_SCHEMA,
                'action': 'reused',
                'reuse_reason': 'validated canonical run (lease gate)',
                'waited': lock.waited,
                'run_path': str(run.path),
                'attempt_path': None,
                'status': run.result.status,
                'measurement_identity': run.resolved.identity.to_dict(),
                'normalized_artifact_identity': run.manifest.get('normalized_artifact_identity'),
                'import_identity': None,
                'preflight_identity': args.measurement_identity,
                'preflight_import_identity': None,
                'select': normalize_selector(json.loads(args.select) if args.select else None),
                'coverage_policy': args.coverage_policy,
                'request': request.to_dict(),
                'declared_request': declared_request,
            })
            return 0

    return asyncio.run(acquire())


def _stale_identities(args, digest: str, import_identity: str | None) -> list[str]:
    """Differences between the scheduled (preflight) and current identities."""
    changed = []
    preflight = args.measurement_identity
    if preflight and not preflight.startswith('unresolved') and preflight != digest:
        changed.append(f'measurement identity: preflight {preflight}, now {digest}')
    if args.import_identity and args.import_identity != import_identity:
        changed.append(f'imported content: preflight {args.import_identity}, now {import_identity}')
    return changed


def _reschedule(out_dpath: Path, summary: dict, stale: list[str]) -> int:
    """The node's kwdagger identity no longer describes this computation."""
    summary = dict(summary, error='identity changed since scheduling; reschedule: ' + '; '.join(stale))
    (out_dpath / 'attempt_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(summary['error'], file=sys.stderr)
    return 3


def main(argv: list[str] | None = None) -> int:
    args = RunNodeCLI.cli(argv=True if argv is None else argv, strict=True, special_options=False)
    request_json, store_dpath = args.request, args.store_dpath
    if request_json is None or store_dpath is None:
        raise SystemExit('--request and --store_dpath are required')
    import asyncio
    import signal
    from dataclasses import replace

    from magnet_evals import (
        EvaluationRequest,
        ExecutionContext,
        ensure_evaluation,
        native_source_identity,
        resolve_evaluation_async,
    )
    from magnet_evals.errors import ImportIdentityMismatch

    from magnet.backends.aiq_evals.pipeline import EVALUATION_SCHEMA
    from magnet.backends.aiq_evals.projection import normalize_selector

    # kwdagger/tmux stop jobs with SIGTERM; turn it into cancellation so
    # aiq-magnet-evals interrupts and reaps its engine worker group (M8).
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    if args.leased_command:
        out_dpath = Path(args.out_dpath)
        out_dpath.mkdir(parents=True, exist_ok=True)
        return gate(args, out_dpath)
    declared_request = json.loads(request_json)
    effective_request = declared_request
    if args.runtime_request_file:
        runtime = json.loads(Path(args.runtime_request_file).read_text())
        declared_request = runtime['declared_request']
        effective_request = runtime['request']
        _apply_runtime_request(args, runtime)
    request_dict = EvaluationRequest.from_dict(effective_request).to_dict()
    select = normalize_selector(json.loads(args.select) if args.select else None)
    out_dpath = Path(args.out_dpath)
    out_dpath.mkdir(parents=True, exist_ok=True)
    roles = json.loads(args.endpoints) if args.endpoints else ({'primary': args.endpoint} if args.endpoint else {})
    assigned = {}
    provenance = json.loads(args.endpoint_provenance or '{}')
    if not args.import_source:
        from magnet.backends.aiq_evals.serving import (
            bind_provenance,
            lease_provenance,
            verify_expected_digests,
            verify_lease,
        )

        try:
            if roles and _truthy(args.verify_serving_provenance) and not args.endpoint_provenance:
                provenance = lease_provenance(roles)
                args.endpoint_provenance = json.dumps(provenance)
                request_dict = bind_provenance(request_dict, provenance)
            verify_expected_digests(provenance, json.loads(args.expected_serving_digests or '{}'))
            assigned = verify_lease(roles, provenance)
        except (OSError, ValueError) as ex:
            return _reschedule(out_dpath, {'status': 'not-run'}, [str(ex)])
    model_endpoints, lease_env = lease_runtime(
        {} if args.import_source else roles, request_dict,
    )
    request = EvaluationRequest.from_dict(request_dict)
    out_dpath = Path(args.out_dpath)
    out_dpath.mkdir(parents=True, exist_ok=True)
    allow_external = _truthy(args.allow_external_symlinks)

    # Before any engine work: does the scheduled identity still hold? Task code,
    # the engine, the adapter, or imported files may have changed since
    # preflight, and then this node's kwdagger identity is stale.
    context = ExecutionContext(
        output_dir=Path(store_dpath), env=lease_env, worker_python=args.worker_python,
        timeout_seconds=args.timeout_seconds, model_endpoints=model_endpoints,
    )
    # Credentials are checked only if ensure() must execute: reuse needs none.
    resolved = asyncio.run(resolve_evaluation_async(request, context, require_secrets=False))
    if provenance:
        resolved = replace(resolved, resolved_facts={
            **resolved.resolved_facts,
            'serving_configuration': {'resolved': provenance, 'assigned': assigned},
        })
    current_import = None if args.import_source is None else native_source_identity(
        args.import_source, allow_external_symlinks=allow_external,
    )
    stale = _stale_identities(args, resolved.identity.digest, current_import)
    if stale:
        return _reschedule(out_dpath, {
            'schema': EVALUATION_SCHEMA, 'status': 'not-run', 'request': request.to_dict(),
            'measurement_identity': resolved.identity.to_dict(), 'import_identity': current_import,
            'preflight_identity': args.measurement_identity, 'preflight_import_identity': args.import_identity,
        }, stale)
    try:
        outcome = ensure_evaluation(
            resolved,
            store_dpath,
            worker_python=args.worker_python,
            timeout_seconds=args.timeout_seconds,
            import_source=args.import_source,
            allow_external_symlinks=allow_external,
            model_endpoints=model_endpoints,
            env=lease_env,
            lock_held=_truthy(args.lock_held),
            # Import exactly the content identified for this acquisition.
            expected_import_identity=args.import_identity or current_import,
        )
    except ImportIdentityMismatch as ex:
        return _reschedule(out_dpath, {
            'schema': EVALUATION_SCHEMA, 'status': 'not-run', 'request': request.to_dict(),
            'measurement_identity': resolved.identity.to_dict(), 'import_identity': current_import,
            'preflight_identity': args.measurement_identity, 'preflight_import_identity': args.import_identity,
        }, [str(ex)])
    identity = outcome.resolved.identity
    summary = {
        'schema': EVALUATION_SCHEMA,
        'action': outcome.action,
        'reuse_reason': outcome.reuse_reason,
        'waited': outcome.waited,
        'run_path': str(outcome.run.path),
        'attempt_path': None if outcome.attempt is None else str(outcome.attempt.path),
        'status': outcome.run.result.status,
        'measurement_identity': identity.to_dict(),
        'normalized_artifact_identity': outcome.run.manifest.get('normalized_artifact_identity'),
        'import_identity': outcome.import_identity,
        'preflight_identity': args.measurement_identity,
        'preflight_import_identity': args.import_identity,
        # How MAGNET projects the run; the projected values are never stored.
        'select': select,
        'coverage_policy': args.coverage_policy,
        'request': request.to_dict(),
        'declared_request': declared_request,
    }
    # The imported files could still change between hashing and copying.
    stale = _stale_identities(args, identity.digest, outcome.import_identity)
    if stale:
        return _reschedule(out_dpath, summary, stale)
    if outcome.run.result.status != 'succeeded':
        (out_dpath / 'attempt_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(f'aiq-magnet-evals run {outcome.run.result.status}: {outcome.run.path}', file=sys.stderr)
        return 2
    _write_evaluation(args, out_dpath, summary)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
