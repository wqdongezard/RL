# PyCharm EvoX Test Manual

## 1. Before You Run

Open the `feature/evox-backend` checkout in PyCharm. Confirm the current
branch in the bottom-right status bar is `feature/evox-backend`; do not test
the old `master` checkout by accident.

Set the project interpreter to:

```text
E:\DevelperKits\miniconda3\envs\rlmato\python.exe
```

Open PyCharm's terminal and verify the runtime:

```powershell
& 'E:\DevelperKits\miniconda3\envs\rlmato\python.exe' -c "import torch, evox; print(torch.__version__); print(torch.cuda.is_available())"
```

Expected: PyTorch prints a version and `True` for CUDA. If CUDA is `False`,
use the CPU quickstart configuration and do not run a YAML whose device is
`cuda`.

If `import evox` fails, install the branch dependencies in this interpreter:

```powershell
& 'E:\DevelperKits\miniconda3\envs\rlmato\python.exe' -m pip install -r requirements.txt
```

## 2. PyCharm Run Configurations

Create one Python run configuration for `scripts/run_experiment.py`.

| Field | Value |
| --- | --- |
| Script path | `$ProjectFileDir$\scripts\run_experiment.py` |
| Working directory | `$ProjectFileDir$` |
| Python interpreter | `E:\DevelperKits\miniconda3\envs\rlmato\python.exe` |

Duplicate it for each YAML below and change only **Parameters**.

## 3. Smoke Test

Run configuration parameters:

```text
--config configs/cec2006_evox_quickstart.yaml
```

This is a CPU smoke test. It runs one task, one seed, 8 generations, and a
single RL training episode. A successful run prints `实验完成。` and an output
directory under `outputs/` with these files:

```text
raw_results.csv
summary.json
report.md
report_zh.md
report_en.md
q_table.json
resolved_config.json
policy_diagnostics.json
figures/
```

Open `summary.json` and confirm:

```json
"optimizer_backend": "evox",
"optimizer_device": "cpu"
```

## 4. CUDA Training

First change `device: cuda` to `device: cpu` if the verification command in
section 1 reported `False`. Otherwise run:

```text
--config configs/cec2006_evox_cuda_train.yaml
```

This is the complete multi-task RL-CDE training configuration. It trains the
Q-table for 120 episodes, then evaluates CDE and RL-CDE on six CEC2006 tasks
with three seeds. The Q-table is saved inside the timestamped output folder.

The formal, like-for-like comparison set is:

| YAML | Backend/device | Purpose |
| --- | --- | --- |
| `configs/cec2006_numpy_train.yaml` | NumPy / CPU | Legacy formal baseline |
| `configs/cec2006_evox_cpu_train.yaml` | EvoX / CPU | Isolate EvoX implementation overhead |
| `configs/cec2006_evox_cuda_train.yaml` | EvoX / CUDA | Test GPU execution path |

All three have the same tasks, seeds, population size, generations, training
episodes, actions, reward settings, and Q-learning settings. Run them one at a
time and compare the `training_wall_clock_time_sec` and
`evaluation_wall_clock_time_sec` fields in each `summary.json`.

To train only, create a second run configuration using
`scripts/train_rl.py` and these parameters:

```text
--config configs/cec2006_evox_cuda_train.yaml
```

To evaluate a trained table later, use `scripts/reuse_qtable_evaluate.py`:

```text
--source-output-dir outputs\YYYYMMDD_HHMMSS_cec2006_evox_cuda_train --q-table final
```

Replace the directory name with the actual training output directory.

## 5. Measure Whether EvoX Is Faster

The two `*_benchmark.yaml` files are only small smoke benchmarks. For a formal
experiment, use the three `*_train.yaml` files in section 4. If you want a
fast initial timing check, run these two configurations separately after
closing unrelated GPU-heavy applications. Both use the same task (`g06`),
seed, population size (160), generation count (300), and fixed baseline action:

```text
--config configs/cec2006_numpy_benchmark.yaml
--config configs/cec2006_evox_cuda_benchmark.yaml
```

Read `mean_wall_clock_time_sec` from each output's `summary.json`, then
calculate:

```text
speedup = NumPy wall-clock seconds / EvoX wall-clock seconds
```

- `speedup > 1`: EvoX is faster for this protocol.
- `speedup = 1`: no meaningful difference.
- `speedup < 1`: EvoX is slower for this protocol.

Run each configuration at least three times and compare the median time. Do
not compare the first run alone because CUDA context initialization can distort
it.

## 6. Important Performance Boundary

The EvoX backend is functional: it uses EvoX `Algorithm` components and Torch
tensors for population initialization, DE mutation, crossover, local search,
repair, selection, archives, and RL action execution.

The current CEC2006/RWCO benchmark formulas remain the original NumPy scalar
functions. Each generation copies the population to CPU for objective and
constraint evaluation, then returns results to the requested device. Therefore
`device: cuda` does **not** currently provide end-to-end GPU acceleration and
can be slower than the NumPy backend for small/medium benchmark runs. This is
an expected result, not a PyCharm configuration error.

For a genuine GPU speedup, port the particular objective and constraint
functions to batched pure-PyTorch operations. The custom problem must accept a
population tensor shaped `[population_size, dimension]`, return a tensor of
objectives, and avoid NumPy, `.cpu().numpy()`, and Python per-individual loops
inside evaluation.

## 7. Troubleshooting

| Symptom | Check |
| --- | --- |
| `No module named evox` | Confirm PyCharm uses `rlmato` interpreter and run `pip install -r requirements.txt`. |
| `CUDA device is unavailable` | Run the section 1 verification; use CPU YAML or install a CUDA-enabled PyTorch build. |
| Outputs appear in an unexpected folder | Use the `输出目录:` printed by the run; the runner always creates a timestamped child folder. |
| No speedup | This is expected with the present NumPy benchmark evaluator; use the benchmark procedure rather than assuming GPU acceleration. |
| Full test suite fails on `g16` | Existing CEC2006 known-optimum/constraint inconsistency; it predates EvoX and is intentionally outside this branch. |
