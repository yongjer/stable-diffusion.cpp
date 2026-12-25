# Contributing

This fork makes the diffusion models of the past year run faster than upstream on
NVIDIA RTX 40 (Ada) GPUs. Its rules differ from leejet/stable-diffusion.cpp: changes are judged by evidence, not by
who or what wrote them. See the [README](README.md#scope) for what is in scope.

## Pull Requests

Keep each PR to one change. AI agents may write the code, the tests, and the PR
description. Every PR states:

- What changed and why.
- The GPU, driver, CUDA version, and the exact command that was run.
- The evidence below that applies.

| Change | Required evidence |
|---|---|
| Faster kernel or fusion | Time before and after on the same machine, from at least three warm runs each |
| Meant to keep the output | Maximum pixel difference against the parent commit with the same seed. It must be 0 |
| Meant to change the output | Side-by-side images, plus the error of the changed op against an exact CPU reference |
| New or changed CUDA op | A numerical check against a CPU reference. Include sizes that are not multiples of the tile |
| Bug fix | A command that fails before the change and passes after it |

PSNR on a finished image is not evidence of correctness. In our tests an Euler
step that was wrong by 10% still scored 31 dB. Compare pixels exactly, or compare
one op against a reference.

Say what you did not test. An honest "not run on a 4090" is useful.

Test code is welcome in a PR. Follow the Conventional Commit subjects in the
history: `perf(cuda):`, `feat:`, `fix:`, `refactor:`, `docs:`, `chore:`.

## Documentation

Write model and component usage guides in `docs/models/` for users. Focus on
supported weights, setup, runnable commands, parameter meanings, output behavior,
and practical limits such as memory requirements. Include technical details only
when they help users choose settings or troubleshoot a problem.

Put shared usage workflows and configuration in `docs/guides/`, and internal
implementation details and development conventions in `docs/development/`.
Keep build, Docker, and troubleshooting guides at the root of `docs/`.
Link new documentation from [the documentation index](docs/README.md) or
[the model index](docs/models/README.md), as appropriate. Keep supported model
entries and their guide links in the project README.

Use **DGL** for the language name in headings, prose, link text, UI labels,
comments, logs, and diagnostics. Preserve literal spellings in commands, files,
paths, and protocol or metadata fields, such as `-M dgl`, `.dgl`, `dgl-templates/`,
and the metadata key `dgl`. Code identifiers follow their existing naming style,
such as `sd_dgl_run`, `sd::dgl`, `SD_DGL_VALUE_TENSOR`, and `DglWorkspace`.

### Model Documentation

Every new model or component integration must include a user guide in
`docs/models/` in the same PR. For a variant or new task of an existing family,
update that family's guide instead of creating a duplicate page. Add new guides
to the model index, and update the supported-model entries and guide links in
the project README when adding a model family or capability.

Model guides should use the model name as their single top-level heading and
start with a short description of supported tasks and compatibility requirements.
`Model files` and `Usage` are required. Use the following sections in order,
omitting other sections when they have no content:

- `Supported variants` when variants need a separate comparison.
- `Model files`, with component, weights/downloads, CLI option, and requirement
  columns. Include tokenizers, projectors, connectors, downloads, conversion, and
  required preprocessing.
- `Usage`, with `Web UI`, `DGL`, and `Legacy CLI` subsections in that order
  where applicable. Group DGL scripts in a task table with descriptive links;
  put shared run instructions below the table. Link to the
  server's shared Web UI guide and list compatible recipes/components. Group
  complete CLI examples by task or variant within this section; do not add a
  separate `Quick start` or `Examples` section. Keep API usage in its own
  subsection when needed.
- `Options` for model-specific settings.
- `Notes and limitations` for input/output constraints, memory requirements,
  and unsupported functionality.

Follow the [model example conventions](docs/models/README.md#example-conventions)
for working directories and shell syntax. Provide Windows PowerShell and
Linux/macOS forms of executable examples. Run DGL templates from the repository
root using `.\build\bin\Release\sd-cli.exe` or `./build/bin/sd-cli`. Run legacy
CLI examples from the build directory using `.\bin\Release\sd-cli.exe` or
`./bin/sd-cli`. Use the corresponding server paths for Web UI startup. Keep
backend-specific examples clearly labeled.
Use multiline commands with mode and
model components first, followed by inputs/prompts, sampling settings, dimensions,
other model options, memory/backend options, and output/seed settings. Preserve
checkpoint-specific values when reorganizing existing examples. Keep example
images next to their commands, and update links when section anchors change.
Keep shared Web UI operating instructions in `examples/server/README.md` and
link to them from model guides. Document shared settings by linking to
`docs/guides/`. Only describe Web UI
recipes and capabilities that already exist; documentation cleanup alone is not
a reason to add or change a built-in recipe.

Before submitting, check download links, relative links, command paths, CLI
options, and any recipe/component mappings against the implementation. Report
which examples were actually run and which were only inspected in the PR's
verification notes.

Keep tensor layouts, internal class names, kernel implementation details,
algorithm derivations, and development history out of usage guides. Keep task-specific
profiling logs, numerical comparison procedures, and test artifacts local, and
summarize relevant verification results in the PR description.

## Application and UI Listings

The [applications and UIs list](docs/ecosystem.md#applications-and-uis) only
includes open-source projects that use `stable-diffusion.cpp` as a backend.
Do not submit PRs to add closed-source applications or UIs.

## Server Recipes

Before adding or changing a built-in server recipe, read and follow the
[built-in recipe policy](examples/server/recipes/README.md). The policy governs
native editing, community editing LoRAs, distinct task checkpoints, external
adapters, native components and layer-count variants. Do not add recipes solely
for style or acceleration LoRAs, separately stored native components, or added
or removed model layers. Explain the task, component compatibility or capability
difference that justifies a new recipe, and verify its required components,
feature declarations and embedded API representation.

## Code Style

Format code according to the repository style before submitting changes.

Formatting follows `.clang-format` (Chromium base, 4-space indent, no tabs). Run `scripts/format-code.sh` or `scripts/format-code.ps1` before opening a PR. Keep C++ standard at C++17-compatible patterns used in this repo.

Naming conventions:

- Use `PascalCase` for class/struct/type names.
- In `PascalCase` names, preserve common abbreviations in uppercase, for example `SD`, `API`, `HTTP`, `JSON`, `RGB`, `VAE`, `TAE`, `LoRA`, and `WebP`.
- Use `snake_case` for functions, methods, variables, and file names unless an existing API requires a different style.
- Use a trailing underscore for private data member names, for example `hidden_size_` or `tokenizer_`.
- Use `.hpp` for model headers under `src/model/`, including new model headers. Do not rename these headers to `.h`. Use `.h` for other C and C++ header files.
- Use macro-based header include guards instead of `#pragma once`.
- Format header include guards as `__SD_{PATH}__`, where `{PATH}` is the header path in uppercase snake case without the file extension. For example, `src/sample.h` should use `__SD_SAMPLE_H__`.
- Do not introduce anonymous namespaces in new or modified code; prefer `static` file-local functions/variables or an explicit named namespace when scoping is needed.
- In `class`/`struct` definitions, place data members before member functions unless an existing type already clearly follows a different pattern.

Some older code in the project may not fully follow the current conventions. Please do not submit PRs that only rewrite existing code to match style rules.

When adding or modifying model implementations, follow the
[model config and weight detection conventions](docs/development/model_config.md).

## Tokenizer Data

New model integrations must use an external `tokenizer.json` by default. Do not
embed new vocabularies or merge tables solely for less widely used models;
these tables increase the binary size for every user.

The embedded-data allowlist is CLIP, T5/UMT5, Qwen 2/3, Mistral, and Gemma 3/4.
Models may reuse an existing embedded tokenizer when its vocabulary and behavior
match their text encoder. Gemma 2 and GPT-OSS require external JSON files.

Adding to this allowlist requires maintainer approval, supported by the model's
usage, reuse across models, and measured binary-size cost. Document the matching
JSON and CLI option for models that require an external tokenizer, and fail
initialization clearly when it is missing.

## AI Contributions

AI-written changes are welcome, including ones a human has not read line by line.
They must meet the same evidence rules as any other change.

- Listing an AI tool as co-author (`Co-Authored-By:`) is allowed and encouraged.
- Agents start from [AGENTS.md](AGENTS.md).
- Do not report a check that did not run. PRs with made-up results are closed.

Changes from this fork that go to leejet/stable-diffusion.cpp must follow that
project's contribution rules instead, which differ on all of the above.

## Dependency Updates

`ggml` points to the `sd.cpp-patched` branch of
[yongjer/ggml](https://github.com/yongjer/ggml/tree/sd.cpp-patched), which is
leejet/ggml plus CUDA patches. A change that needs a ggml patch should say so and
link the ggml commit. Update other dependencies only when a change needs it.

## Security & Configuration

Do not commit model weights, secrets, or local absolute paths. Keep large binaries out of git unless intentionally tracked release assets.
