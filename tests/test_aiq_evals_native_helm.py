"""Native HELM request, measurement reuse, and claim-facing model evidence."""

import json

import pytest
from aiq_evals_support import (
    HELM_ALGO,
    HELM_PYTHON,
    HELM_SELECT,
    REQUIRED,
    evaluate,
    evaluation_node,
    evaluations,
    needs_helm,
    recipe_rows,
    write_recipe,
)


@needs_helm
def test_native_helm_reuses_legacy_measurement_and_exposes_deployment(tmp_path):
    if not REQUIRED:
        pytest.importorskip('magnet_evals.helm_config')
    from magnet_evals import load_run

    legacy = {**HELM_ALGO, 'select': HELM_SELECT}
    shared = {
        key: value for key, value in legacy.items()
        if key not in {'engine', 'task', 'task_options'}
    }
    out = tmp_path / 'out'
    for name, params in (
        ('legacy', legacy),
        ('native', {**shared, 'helm_config': {
            'run_entries': ['simple_mcqa:model=simple/model1'],
            'max_eval_instances': 1,
        }}),
        ('distinct', {**shared, 'helm_config': {
            'run_entries': ['simple_mcqa:model=simple/model1'],
            'max_eval_instances': 2,
        }}),
    ):
        card_path = write_recipe(
            tmp_path, {'evaluate': evaluation_node(params, worker=HELM_PYTHON)}, name=name,
        )
        recipe, card = evaluate(card_path, out)
        assert card.result == 'VERIFIED'
        prefix = 'metrics.evaluate.models.primary.configuration.resolved'
        assert any(
            result['row'].get(f'{prefix}.deployment.name') == 'simple/model1'
            and result['row'].get(f'{prefix}.deployment.tokenizer') == 'simple/tokenizer1'
            for result in recipe_rows(recipe)
        )

    receipts = [json.loads(path.read_text()) for path in evaluations(out)]
    assert sorted(receipt['action'] for receipt in receipts) == ['executed', 'executed', 'reused']
    runs = [load_run(path) for path in {receipt['run_path'] for receipt in receipts}]
    assert len(runs) == 2
    assert {run.result.records[0].coverage.processed for run in runs} == {1, 2}
