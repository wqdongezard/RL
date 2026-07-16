# EvoX Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a selectable EvoX/PyTorch backend for fixed CDE and RL-CDE while keeping NumPy as the default baseline.

**Architecture:** Preserve `Optimizer.optimize` and existing artifacts. Put batched Torch problem evaluation, tensor CDE, and RL control integration in `src/evox_adapter`; choose it from `optimizer.backend` in the runner.

**Tech Stack:** Python, PyTorch CUDA, EvoX, NumPy, unittest.

---

### Task 1: Add Backend Configuration

**Files:** `requirements.txt`, `src/experiments/runner.py`, `tests/test_evox_runner.py`

- [ ] Write failing tests: default backend is `numpy`; invalid `optimizer.backend` raises `ValueError`.
- [ ] Run `E:\DevelperKits\miniconda3\envs\rlmato\python.exe -m unittest tests.test_evox_runner -v` and confirm failure.
- [ ] Add `evox[default]>=1.3.0`; normalize and validate `optimizer.backend` (`numpy` or `evox`) and `optimizer.device`.
- [ ] Rerun the test and commit `feat: add EvoX backend configuration`.

### Task 2: Port Benchmark Evaluation

**Files:** `src/core/problem.py`, `src/benchmarks/cec2006.py`, `src/benchmarks/cec2020_rwco.py`, `src/evox_adapter/problem.py`, `tests/test_evox_problem_adapter.py`

- [ ] Write failing equivalence tests for g06, rwco17, all registered tasks, and CUDA placement when available.
- [ ] Run `E:\DevelperKits\miniconda3\envs\rlmato\python.exe -m unittest tests.test_evox_problem_adapter -v` and confirm adapter import failure.
- [ ] Implement batched `torch_evaluate_batch(population)` for every scalar specification. Inputs are `[population, dim]`; objective is `[population]`; each constraint matrix is `[population, constraints]`. Preserve every constant, sign, and tolerance.
- [ ] Implement adapter output tensors for objective, raw/normalized violation, and feasibility; rerun tests; commit `feat: add batched Torch benchmark evaluation`.

### Task 3: Implement Tensor CDE

**Files:** `src/evox_adapter/cde.py`, `tests/test_evox_cde.py`

- [ ] Write failing tests for result contract, fixed-seed determinism, strict archive semantics, repair behavior, and CUDA execution.
- [ ] Run `E:\DevelperKits\miniconda3\envs\rlmato\python.exe -m unittest tests.test_evox_cde -v` and confirm import failure.
- [ ] Add a device-local generator, distinct DE parent selection, binomial crossover, tensor local search and repairs, epsilon-level selection, strict archive, and current generation snapshots. No candidate may be evaluated through NumPy.
- [ ] Rerun CPU/CUDA tests and commit `feat: implement vectorized EvoX CDE backend`.

### Task 4: Implement RL-CDE and Runner Selection

**Files:** `src/evox_adapter/rl_cde.py`, `src/evox_adapter/backend.py`, `src/experiments/runner.py`, `tests/test_evox_rl_cde.py`, `tests/test_evox_runner.py`

- [ ] Write failing tests for RL Q-table update and runner construction of `EvoX-CDE` and `EvoX-RL-CDE`.
- [ ] Run `E:\DevelperKits\miniconda3\envs\rlmato\python.exe -m unittest tests.test_evox_rl_cde tests.test_evox_runner -v` and confirm failure.
- [ ] Reuse existing policy selection, rewards, TD updates, and snapshots around the tensor generation kernel. The factory validates EvoX import and requested device before running.
- [ ] Rerun tests and commit `feat: add EvoX RL-CDE backend`.

### Task 5: End-to-End Verification and Publication

**Files:** `configs/cec2006_evox_quickstart.yaml`, `README.md`, `src/experiments/runner.py`, `tests/test_evox_runner.py`

- [ ] Write a failing artifact test requiring `optimizer_backend: evox` in the summary.
- [ ] Add CPU quickstart, summary field, and README guidance for installation, CPU/CUDA settings, custom Torch problems, and determinism boundaries.
- [ ] Run `E:\DevelperKits\miniconda3\envs\rlmato\python.exe -m unittest discover -s tests -v`.
- [ ] Run `E:\DevelperKits\miniconda3\envs\rlmato\python.exe scripts/run_experiment.py --config configs/cec2006_evox_quickstart.yaml`.
- [ ] Commit the documentation and push verified commits to `origin/master`.
