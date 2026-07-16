# EvoX Backend Design

## Goal

Add an EvoX-backed execution path for the project's fixed CDE and RL-CDE
optimizers while retaining the existing NumPy implementation as the default,
reproducible baseline.

## Scope and Compatibility

- The existing `numpy` backend remains the default. Current configuration files
  and commands retain their behavior without modification.
- A new `evox` backend is selected with `optimizer.backend: evox`.
- The EvoX backend accepts the current `CDEConfig`, `CDEAction`,
  `ConstrainedProblem`, `TabularQAgent`, state encoder, reward configuration,
  callbacks, and `OptimizationResult` contracts.
- The first supported problem suite is the existing CEC2006 and CEC2020 RWCO
  registry. Unsupported user-defined problems fail early with an actionable
  error explaining that their objective and constraints must support batched
  PyTorch evaluation.
- This change does not remove, rename, or silently alter the legacy NumPy
  implementations or historical output formats.

## Architecture

Create `src/evox_adapter/` as a focused integration layer.

- `problem.py` converts an existing `ConstrainedProblem` into a batched
  PyTorch/EvoX-compatible evaluator. It owns conversion of bounds, objective
  values, inequality/equality constraint residuals, raw violation, normalized
  violation, and strict feasibility masks.
- `cde.py` implements tensorized constrained differential evolution over the
  adapter evaluator. It keeps population, evaluations, strict archive, and
  generation statistics in tensors; the public wrapper returns the project's
  existing `OptimizationResult` and generation snapshots.
- `rl_cde.py` shares the tensor evolution kernel but obtains one `CDEAction`
  per generation from the current tabular Q-learning policy. The policy and
  monitor remain outside compiled regions because their state is Python-based.
- `backend.py` selects the legacy or EvoX optimizer from normalized experiment
  configuration. `ExperimentRunner` remains the single orchestration point.

The EvoX implementation uses PyTorch tensors for population-level operations
and can run on CPU or CUDA. It exposes an EvoX `Algorithm` integration where
the installed EvoX API permits it, but preserves the project-level optimizer
interface so training, reports, and Q-table checkpoints remain unchanged.

## Semantics

The EvoX backend must preserve the current algorithm semantics:

- Minimize objective values.
- Apply epsilon-level feasibility comparison during each generation and strict
  feasibility comparison for the best-so-far archive.
- Use the existing action fields: `F`, `CR`, local-search probability/sigma,
  repair probability/attempts/sigma/blend.
- Record the same generation-level fields consumed by reports, progress
  callbacks, state encoding, rewards, and task sampling feedback.
- Use a deterministic, local PyTorch generator for each optimization seed.
  Exact candidate-for-candidate equality with NumPy is not required because
  the random-number generators differ; invariants, result shape, feasibility
  rules, callback history, and deterministic repeatability within each backend
  are required.

## Failure Handling

- `optimizer.backend` accepts only `numpy` and `evox`; other values fail at
  configuration load time.
- Selecting `evox` without EvoX/PyTorch installed reports the required install
  command and does not fall back to NumPy silently.
- CUDA is opt-in through configuration. If requested but unavailable, startup
  fails before starting an experiment; CPU is the default.
- The optional acceleration path must be explicitly enabled. Correctness does
  not depend on `torch.compile` or CUDA.

## Verification

- Unit tests cover batched objective/constraint adaptation, violation masks,
  epsilon comparison, archive preservation, seeded determinism, and CPU
  execution for fixed CDE.
- RL-CDE tests cover per-generation action selection, Q-table update behavior,
  fallback policy behavior, and output compatibility.
- Integration tests create a minimal `ExperimentRunner` configuration for each
  backend and verify output artifacts and records have compatible schemas.
- CUDA tests are conditional on an available CUDA device and validate device
  placement plus a finite optimization result.
- The full existing test suite remains green with the default NumPy backend.

## Documentation and Delivery

Document installation, the backend configuration switch, CPU/CUDA examples,
and the present compatibility boundary in the project README. Commit the
design, implementation, tests, and documentation as separate focused commits;
push them to the existing `origin` remote after fresh verification.
