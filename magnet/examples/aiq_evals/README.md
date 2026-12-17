# aiq-magnet-evals recipes (integration plan M7)

These recipes obtain their evaluations through
[aiq-magnet-evals](https://github.com/AIQ-Kitware/aiq-magnet-evals) using
`magnet.backends.aiq_evals.EvaluationNode`. Each exposes `metrics.evaluate.score`
only when its `select` names exactly one metric and the evidence is eligible.

Harbor, SWE-bench Verified, and Pro V2 smoke recipe preparation and serving
provenance checks are documented in [SWEBENCH.md](SWEBENCH.md).

| Recipe | Engine | Kind |
| --- | --- | --- |
| `helm_generation.yaml` | HELM (built-in `simple_mcqa`, local `simple/model1`) | generation |
| `olmo_generation.yaml` | OLMo Eval (mock provider) | generation |
| `inspect_generation.yaml` | Inspect (deterministic `aiq_example` provider) | generation |
| `olmo_agent.yaml` | OLMo Eval (OpenAI Agents scaffold, OpenAI-compatible endpoint) | agent/tool |
| `inspect_agent.yaml` | Inspect (`use_tools`, tool runs in the `local` sandbox) | agent/tool |
| `mixed_engines.yaml` | HELM and Inspect, compared through an explicit node | comparison |

The OLMo and Inspect tasks are the installed `magnet_evals.examples` modules, so
no aiq-magnet-evals source checkout is needed.

## Running

Engines never run in MAGNET's interpreter. Install MAGNET with
`aiq-magnet[aiq-magnet-evals]`, then give every evaluation node its engine's worker
interpreter:

```bash
magnet evaluate_new magnet/examples/aiq_evals/inspect_generation.yaml \
    --output_path ./results_aiq_evals \
    --params='matrix: {evaluate.worker_python: /path/to/inspect-venv/bin/python}'
```

`mixed_engines.yaml` has two evaluation nodes: set `helm.worker_python` and
`inspect.worker_python`.

A worker environment needs its engine at the verified pin: HELM
`crfm-helm==0.5.14`, Inspect `inspect-ai==0.3.272`, or an OLMo Eval checkout at
`73ade80e` synced from its lock. It does not need aiq-magnet-evals installed:
the worker imports the caller's copy.

`olmo_agent.yaml` expects an OpenAI-compatible endpoint at
`http://127.0.0.1:8000/v1`. The deterministic example endpoint is

```bash
python -m magnet_evals.examples.chat_server --port 8000 &
export OPENAI_API_KEY=example-local-key   # any value; it is never persisted
```

To use a leased model instead, set `perf_params.endpoint` to an infer-stack
alias and the model binding to the name it serves, and run with leasing enabled.
Other roles can be leased too, e.g. an Inspect grader:
`perf_params.endpoints: {grader: judge-alias}`. One lease holds every alias. The
node decides at run time, under the store's acquisition lock, whether a lease
is needed at all: a stored result is reused without one.

## Native Inspect configuration

Use the development evaluator checkout that supports `inspect_config` for
this form. Install it in the MAGNET environment using
`python -m pip install -e /path/to/aiq-magnet-evals`. The released evaluator
still supports the original recipes above.

For the generation recipe, replace the request parameters in
`evaluate.algo_params` with this mapping and retain the existing selector.

```yaml
data_revision: example-v1
models:
  - {role: primary, model: local, provider: aiq_example, revision: local-v1}
inspect_config:
  tasks: "python:magnet_evals.examples.inspect_tasks:generation"
  model: aiq_example/local
  registration_modules: [magnet_evals.examples.inspect_tasks]
select: {metric: accuracy, scorer: match}
```

## Native HELM configuration

Use a development evaluator checkout that supports `helm_config`. To run
`helm_generation.yaml` with a native run entry, use the following
`evaluate.algo_params` mapping. Set `evaluate.worker_python` to the HELM worker
as in the other recipes.

```yaml
task_revision: helm-builtin
data_revision: helm-builtin
models:
  - {role: primary, model: simple/model1, revision: local-v1}
helm_config:
  run_entries: ["simple_mcqa:model=simple/model1,model_deployment=simple/model1"]
  max_eval_instances: 10
select: {metric: exact_match, group: test, score: null}
```

Sweep `evaluate.helm_config` over mappings to vary a run expander or
instance limit. The worker resolves the registered deployment at execution.
For this selector, `metrics.evaluate.models.primary.configuration.resolved`
contains fields such as `deployment.name`, `deployment.tokenizer` and
`generation.temperature`. The saved evaluator bundle also retains HELM's
native run spec and output files.

## Identity, reuse, and dry runs

Ordinary scheduling and dry runs both compile from the declared request and
check the selector and coverage policy. The generated job resolves its
measurement identity in the worker or container when it executes. Completed
node outputs use the scheduler's file-existence check. A new declared
revision or an explicit refresh selects changed inputs for execution.

Nodes that differ only in `select` share one native evaluation. If they run
concurrently (for example under `--backend tmux`), one executes it and the
others wait and reuse it.
