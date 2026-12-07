# Dataset attribution and scope

This directory contains a small, deterministically selected **adapted workload suite**, not official HumanEval or Dolly benchmark scores. Selection and filtering happen before model execution. The six development records and twelve evaluation records have disjoint source IDs and exact context hashes.

## Dolly-derived text

Source: Databricks, [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k). License: [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The original dataset was created by Databricks employees. Original category, row index, pinned revision, URL, and source-file SHA-256 are retained in the suite and `sources.lock.json`.

Changes: selection of extraction, summarization, and creative-writing instructions; combination of instructions and contexts; and newly written two-phase instructions around separately selected passages. Dolly-derived prompt records in this directory remain CC BY-SA 3.0. They are not relicensed under the project's code MIT license. Wikipedia-derived source content may retain its own attribution requirements; follow the source dataset's provenance.

## HumanEval-derived code

Source: OpenAI, [human-eval](https://github.com/openai/human-eval), copyright OpenAI. License: [MIT](https://github.com/openai/human-eval/blob/master/LICENSE). The source data commit and SHA-256 are pinned. The original task ID is recorded.

Changes: concatenate the original function prompt and canonical solution, then ask for a function rename and return of the revised code. This is a code-editing workload, **not HumanEval pass@1**. Neither source code nor generated code is executed.

## Phase workloads

Two phases are requested using `[COPY]` and `[ORIGINAL]` markers, in both orders. These are synthetic stress instructions grounded in disjoint public passages. The model may not obey the instructions: reports must check both markers and coverage of the copied passage, not assume a transition happened. Phase labels and benchmark categories are never passed to the controller.

The suite is small and may have appeared in model pretraining. It evaluates system performance and exact token parity, not out-of-distribution model quality or answer correctness.
