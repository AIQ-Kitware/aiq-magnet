"""Integration of the native Inspect request format with serving provenance."""

import json
import shutil

import pytest
import yaml

from aiq_evals_support import (
    INSPECT_PYTHON,
    evaluate,
    evaluation_node,
    evaluations,
    needs,
    needs_inspect,
    recipe_rows,
    write_recipe,
)


@needs_inspect
@needs(shutil.which('infer-stack') is not None, 'needs the infer-stack CLI')
def test_inspect_native_config_with_two_serving_realizations(tmp_path, monkeypatch):
    from magnet.backends.aiq_evals.serving import catalog_provenance
    from magnet.leasing import LeaseSettings
    from magnet_evals import EvaluationRequest, load_run

    from aiq_evals_support import REQUIRED

    probe = {'inspect_config': {'tasks': 'test', 'model': 'aiq_example/local'}}
    if not REQUIRED:
        from magnet_evals.errors import RequestValidationError

        try:
            EvaluationRequest.from_dict(probe)
        except RequestValidationError:
            pytest.skip('needs an aiq-magnet-evals checkout with native Inspect requests')

    deployment = {'models': {'weights': {'source': 'hf://example/weights', 'revision': 'a' * 40}},
                  'endpoints': {}}
    for alias, dtype in (('baseline', 'auto'), ('alternate', 'fp8_e4m3')):
        deployment['endpoints'][alias] = {
            'model': 'weights', 'engine': 'vllm', 'served_name': 'local',
            'runtime': {'image': 'example/vllm@sha256:' + 'b' * 64,
                        'extra_args': [f'--kv-cache-dtype={dtype}']},
        }
    catalog_path = tmp_path / 'catalog.yaml'
    catalog_path.write_text(yaml.safe_dump(deployment))
    monkeypatch.setenv('INFER_STACK_CATALOG', str(catalog_path))
    monkeypatch.setenv('INFER_STACK_BACKEND', 'null')
    monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path / 'data'))
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'config'))
    monkeypatch.delenv('INFER_STACK_LEASE_ID', raising=False)
    monkeypatch.delenv('INFER_STACK_ENDPOINT_DESCRIPTOR', raising=False)
    task = 'python:magnet_evals.examples.inspect_tasks:generation'
    registrations = ['magnet_evals.examples.inspect_tasks']
    common = {
        'data_revision': 'example-v1',
        'models': [{'role': 'primary', 'model': 'local', 'provider': 'aiq_example', 'revision': 'a' * 40}],
        'select': {'metric': 'accuracy', 'scorer': 'match'},
    }
    native = {'inspect_config': {'tasks': task, 'model': 'aiq_example/local',
                                 'registration_modules': registrations}}
    legacy = {'engine': 'inspect_ai', 'task': task,
              'engine_options': {'registration_modules': registrations}}
    out = tmp_path / 'out'
    for alias, config, name, dtype in (
        ('baseline', legacy, 'legacy', 'auto'),
        ('baseline', native, 'native', 'auto'),
        ('alternate', native, 'alternate', 'fp8_e4m3'),
    ):
        digest = catalog_provenance({'primary': alias})['primary']['digest']
        spec = {**common, **config, 'expected_serving_digests': {'primary': digest}}
        fpath = write_recipe(tmp_path, {'evaluate': evaluation_node(
            spec, worker=INSPECT_PYTHON, endpoint=alias,
        )}, name=name)
        recipe, card = evaluate(fpath, out, lease_settings=LeaseSettings(enabled=True))
        assert card.result == 'VERIFIED'
        rows = recipe_rows(recipe)
        assert any(row['row'].get('metrics.evaluate.models.primary.serving.assigned.kv_cache_dtype') == dtype
                   for row in rows)
    records = [json.loads(path.read_text()) for path in evaluations(out)]
    assert sorted(record['action'] for record in records) == ['executed', 'executed', 'reused']
    runs = {record['run_path']: load_run(record['run_path']) for record in records}
    assert len(runs) == 2
    assert len({run.resolved.identity.digest for run in runs.values()}) == 2
    assert all(run.result.samples for run in runs.values())
