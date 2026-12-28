# Instructions for stable-diffusion.cpp

This document is for AI coding agents working in this repository. It should
describe agent-specific workflow, repository routing, editing boundaries, and
project-specific pitfalls.

This is an independent performance fork of leejet/stable-diffusion.cpp for NVIDIA
RTX 40 (Ada, SM89) GPUs. AI-written changes are welcome here and are judged by
evidence; `CONTRIBUTING.md` lists what each kind of change must show.

For general contribution rules, including PR scope, commit conventions, code
style, dependency updates, security hygiene, and AI-assisted contribution policy,
see `CONTRIBUTING.md`.

---

## Agent Operating Rules

Before analyzing or modifying the repository:

1. Read this file. If `AGENTS.local.md` exists in the repository root, read
   and follow its additional instructions for this checkout.
2. Use `rg` / `rg --files` or directory listing commands to confirm the current
   tree before relying on a path.
3. Start from `src/` and relevant `docs/` for runtime behavior.
4. Read the relevant code before editing.
5. Prefer the smallest change that fits the existing architecture.
6. Report focused verification and mention any tests not run.

Agents must not:

* Push to `upstream` (leejet/stable-diffusion.cpp), create PRs, or submit
  issue/PR comments on the user's behalf. Pushing to `origin` (this personal
  fork, yongjer/stable-diffusion.cpp) is allowed.
* Create commits unless the user explicitly requests that specific commit.
* Modify `ggml/`, `thirdparty/`, or `examples/server/frontend/` unless
  explicitly requested and necessary.
* Read large local model files or tokenizer vocabulary files.
* Rewrite unrelated code for style-only reasons.
* Add secrets, model weights, generated binaries, local absolute paths, or
  machine-specific output.

When a change is large, architectural, or likely to affect public behavior,
pause and present a short plan before editing.

---

## Direction of This Fork

* The goal: every model released in the past year is faster than the latest
  upstream on RTX 40. The scoreboard is in `docs/rtx40.md`. A model that was not
  measured counts as unknown, not as a win.
* Prefer work on shared paths (INT8 ConvRot linear layers, attention, VAE
  convolutions, weight streaming) over work that helps one model. Most models of
  the past year ship INT8 ConvRot weights.
* The headline numbers appear in `README.md`, `docs/rtx40.md`, and the GitHub Pages
  site `docs/index.html`. Change all three together, and check every claim about
  upstream against its latest commit.
* Merge upstream before comparing. Many upstream speedups target these models.
* After a merge, check that every fusion still matches. A fusion that stops
  matching gives correct images and no error, only a slower run.
* Optimize for Ada first. A change may drop portability to other backends in
  CUDA-only files, but shared code must still build without CUDA.
* Prefer optimizations that keep the output bit-identical. They need no image
  review and can be proven correct with a pixel comparison.
* Profile before optimizing. On the RTX 4060 Ti most remaining time outside the
  INT8 GEMMs is limited by memory bandwidth, so count the bytes that a kernel
  reads and writes first.
* Gate tuning on what it depends on (SM count, L2 size, bandwidth, row count),
  not only on `major == 8 && minor == 9`. Only the RTX 4060 Ti has been measured;
  never claim results for other cards.
* Take upstream changes by merge, not by rebasing `master`. The published history
  of this fork must not be rewritten.

---

## Verification in This Fork

`test/`, `HANDOFF.md`, and `TASK.md` exist only in the owner's local checkout and
are never committed. When `test/verify` is missing, say that nothing was verified.

* Read `HANDOFF.md` (state, decisions, failed approaches) and `TASK.md` before
  starting, and update both when done.
* Run `test/verify` after every change, and `test/verify --full` before a commit
  and after merging from `upstream/master`. Report the line it prints. It
  rebuilds both CUDA builds first, so never test with older binaries.
* A failing check means the change is wrong. Do not loosen limits, extend
  `test/known-format-failures.txt`, or replace expected images to make it pass.
  `test/acceptance/README.md` covers changes that are meant to alter the output.
* Add a case to `test/regress/op_test.cpp` for every new or changed CUDA op.
* Ask the user before: force-pushing, downloading or deleting model files,
  deleting build directories, Docker images or `bench-*` data, and stopping a
  `zit-server` or `qi21-server` that you did not start.

---

## Repository Map and Editing Boundaries

This is a routing map for agents, not a full architecture document. The layout
can change, so verify paths before using them. Do not inspect excluded
large-data directories while checking the tree.

### Primary Project Code

Core implementation lives under `src/`.

Current source layout includes:

* `src/api/` - C API options, generation requests, and translation to DGL.
* `src/core/` - shared tensor, ggml integration, backend, graph, RNG, and utility
  code.
* `src/dgl/` - DGL compilation, execution, and built-in operations. See the
  [DGL architecture guide](docs/development/dgl.md) for layer boundaries.
* `src/model/` - model families and model components.
* `src/model_io/` - model file loading, GGUF, safetensors, pickle, and related
  serialization helpers.
* `src/runtime/` - sampling, denoising, guidance, caching, preprocessing, and
  runtime execution helpers.
* `src/weights/` - weight residency state and reclaim decisions. See the
  [weight residency internals](docs/development/weights.md).
* `src/tokenizers/` - tokenizer implementations.
* `src/conditioning/` - conditioning and prompt-related implementation.
* `src/extensions/` - optional feature extensions.
* top-level `src/*.cpp` and `src/*.h` files - public implementation entry
  points, model loading, conversion, versioning, and shared managers.

`src/tokenizers/vocab/` contains large tokenizer vocabulary data. Do not read or
parse files in this directory; reference the path only when necessary.

### Public API

`include/` contains the C API exposed by the project. Currently the primary
public header is `include/stable-diffusion.h`.

Treat public headers as stable API. Avoid breaking compatibility unless the user
explicitly requests it. If public behavior changes, update relevant examples or
documentation.

### Examples

`examples/` contains programs demonstrating library usage.

* `examples/cli/` - command line program for running models, testing features,
  and debugging.
* `examples/common/` - shared example support code.
* `examples/server/` - server application built on top of the library.
  Before modifying built-in recipes, read and follow
  [the built-in recipe policy](examples/server/recipes/README.md).
* `examples/server/frontend/` - git submodule containing independent frontend
  code. Avoid modifying it unless explicitly requested.

### Documentation and Tooling

* `docs/` - documentation for supported models, build options, behavior, and
  workflows; start from `docs/README.md`.
* `docs/dgl/` - index and run instructions for DGL examples.
* `dgl-templates/` - runnable DGL examples grouped by model and shipped as
  built-in Web UI templates.
* `docs/models/` - model and component usage guides, including LoRAs, adapters,
  auxiliary models, and model-specific examples.
* `docs/guides/` - shared usage workflows, configuration, and performance guides.
* `docs/development/` - internal implementation and model integration conventions.
* `scripts/` - development, model processing, build automation, formatting, and
  tooling scripts.
* `cmake/` - CMake support modules.
* `docker/` - Docker-related project files.
* `assets/` - documentation assets; not runtime code.

### External, Local, and Generated State

* `ggml/` - git submodule for the ggml dependency.
* `thirdparty/` - vendored third-party dependencies.
* `models/` - local model storage. Ignore this directory and do not read model
  files.
* `test/` - local testing scripts. Use only when relevant to the task.
* `build/`, `build_*`, and similar directories - generated build outputs.
  Inspect them only when debugging a build result.

---

## Agent Workflow for Code Changes

1. Identify the relevant modules under `src/`.
2. Check whether the change touches the public API in `include/`.
3. Consult relevant `docs/` and examples before changing user-facing behavior.
4. For model or component integrations, read and follow
   [the model documentation requirements](CONTRIBUTING.md#model-documentation).
   Add or update the usage guide and relevant index/README entries in the same
   change. Treat the integration as incomplete until this documentation is included.
5. Follow existing local patterns before adding new abstractions.
6. Keep edits scoped to the requested behavior.
7. Run the narrowest useful build, test, or inspection command available.

Regenerate [the DGL built-in catalog](docs/dgl-builtins.md) whenever a
registered function is added, removed, renamed, or changes its parameters,
defaults, or outputs. Run the `dgl-update-builtins` CMake target to
regenerate the catalog and `dgl-check-builtins` to verify it. Update the
DGL guide or examples when a built-in changes behavior.

Follow `CONTRIBUTING.md` for formatting, naming, PR expectations, dependency
update policy, and security rules. For tokenizer additions, follow its embedded-data
allowlist and default to an external `tokenizer.json`.

### Reviewing Optimizations

Follow the guidance on [numeric constants](CONTRIBUTING.md#numeric-constants)
and [performance optimizations](CONTRIBUTING.md#performance-optimizations).

* Treat user-provided models, commands, and hardware as benchmark cases.
  Review the full diff for assumptions specific to those cases. Trace new
  numeric literals, named constants, and helper checks to their source.
  Check that derived values are computed and fixed limits are justified.
* If an optimization needs a model-specific exception, explain why
  the general path is insufficient and get the user's approval before adding it.
* Include the verification results, remaining model-specific exceptions,
  and untested configurations in the handoff. Explain new shape restrictions
  and give the measurements behind tuning thresholds.

---

## Code Comments

Keep comments rare and useful.

Do not add comments that only describe what the code does. Add comments only
when the code cannot fully express the logic, the logic is unusually complex, or
there are historical reasons, invariants, constraints, compatibility concerns,
or known pitfalls that future maintainers need to understand.

Do not add task-specific comments that will be meaningless after review.

Examples from the current codebase:

```cpp
// GOOD: explains a safety constraint that is not obvious from the assignment.
// From src/model_io/pickle_io.cpp.
// Non-tensor checkpoint metadata can use REDUCE for arbitrary
// Python objects. Do not execute it; keep stack shape only.
stack.push_back(make_none_value());

// BAD: describes only what the next line does.
// Set the token count to zero.
token_count = 0;
```

---

## Text File Encoding

When reading or editing repository text files:

* Prefer UTF-8 with LF for Markdown, frontend source, JSON, and other text-first
  project files unless the file already clearly uses a different encoding.
* Do not assume terminal output encoding matches file encoding on Windows.
* A file that looks garbled in PowerShell output may still be valid UTF-8.
* When inspecting UTF-8 files in PowerShell, prefer explicit UTF-8 reads such as:
  * `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8`
  * `Get-Content -Encoding utf8 <path>`
* Avoid rewriting a file purely because console output looked garbled; verify
  the actual file encoding first.

---

## Tensor and Layout Notes

Additional tensor/layout rules for this codebase:

* `sd::Tensor` shape order is not PyTorch/NumPy-style. `shape()[0]` is the
  lowest and most contiguous dimension, and higher indices are higher
  dimensions.
* Broadcasting for `sd::Tensor` must align dimensions from low to high dimension
  indices. If one tensor has fewer dimensions, append implicit `1`s at the
  higher-dimension end.
* `ggml_n_dims` / `ggml_n_dims(tensor)` can drop trailing singleton high
  dimensions. Do not assume a logical trailing dimension of `1` will still be
  counted in ggml metadata.
* Internal tensor-returning interfaces use an empty `sd::Tensor` to represent
  null, absent, or failure states. Do not add `std::optional<sd::Tensor<...>>`
  for internal APIs unless a distinct semantic state is truly required.
