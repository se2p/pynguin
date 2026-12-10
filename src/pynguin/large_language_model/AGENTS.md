<!--
SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

# Large Language Model Integration

<!-- Parent: ../AGENTS.md -->

This directory contains the optional LLM integration for Pynguin, which enhances test generation using OpenAI's language models. This feature requires the `openai` extra to be installed.

**Timestamp:** 2026-07-09

## Overview

The LLM integration provides AI-assisted test generation capabilities:
- Test case generation from module source code
- Assertion generation for existing test cases
- Type inference for function parameters
- Local search for improving branch coverage
- Targeting uncovered callables

### Core Components

- **LLMClient & OpenAIClient** (`client.py`): Unified API interfaces
  - `LLMClient`: Abstract base client defining request and response tracking interfaces.
  - `OpenAIClient`: Concrete implementation that communicates with OpenAI via the official SDK, implementing unified retries, backoff, timeout limits, and token tracking.

- **RenderedRequest** (`request.py`): Request value object
  - Encapsulates the messages array, model, temperature, max_tokens, and stop parameters.
  - Generates reproducible cache key hashes representing the request.

- **LLMAgent** (`llmagent.py`): High-level task wrapper
  - Orchestrates API queries for test generation, uncovered targets, and assertion extraction.
  - Extracts Python code from responses, increments stats, and records debug logs.

- **Module context** (`context.py`): What search-time prompts show of the module under test
  - `large_language_model.context_representation`: `SOURCE` (default), `SIGNATURES`
    (signatures, value-free class attributes and first docstring lines) or `STUB` (a `.pyi` next to the module, a typeshed
    stub, or one generated from the source). Falls back to runtime signatures if the source
    cannot be read.
  - Used by seeding, uncovered-targets/stall/producer, pool-enrichment and LLDynaMOSA's
    LOGOS escalation prompts through `llmagent.get_module_context()`; other prompts,
    including LOGOS-DynaMOSA's, use `get_module_source_code()`.
  - A context over `max_context_chars` is reduced in stages: strip comments, replace
    non-target then all function bodies by `...`, truncate.

- **LLMTestCaseHandler** (`llmtestcasehandler.py`): Test case processing
  - Extracts test cases from LLM output.
  - Converts LLM-generated code to TestCase chromosomes.
  - Integrates with deserializer and rewriter.
  - Saves intermediate results for debugging.

- **Call tracing** (`tracing.py`): Structured per-call records
  - `LLMCallRecord`: purpose, targets, ids of the shown population tests, prompt, response,
    latency, tokens, retries, outcome, deserialisation counts, repair attempt index, parent
    call id and module context size (`context_chars`) of one logical call.
  - Covers calls made through `LLMAgent`. Direct LLM client users are not traced: type inference
    and refinement (`refinement/llm_client.py`).
  - Written as JSON lines to `<trace_dir>/llm_calls.jsonl` when `large_language_model.trace_dir` is set.
  - Feeds the `LLMCallsSucceeded` / `LLMCallsFailed` / `LLMCallsTimedOut` runtime variables and
    the mean module context size `LLMContextChars`.
  - Search-time calls go through `LLMTestCaseHandler.generate_chromosomes`, which parses the
    response, records the deserialisation result and, with `repair_attempts > 0`, asks for a
    repair in the same conversation (`ConversationRepairPrompt`).
- **Stall/producer answers** (`LLMOSAAlgorithm._execute_answer`): their tests are executed
  on the search thread when they arrive (the tracer is single-threaded); failing ones are
  repaired in their own conversation (`repair_attempts`), the repair call running in the
  background as a `CallPurpose.REPAIR` query. The calls of one query form one `_Answer`,
  which counts once for its targets when its last repair ends; a stall's follow-up
  (`_after_stall_result`, e.g. LOGOS escalation) and its back-off check wait for it, and the next stall query waits for that check. Counters: `LLM{Producer,Stall}TestsFailing`,
  `...RepairCalls`, `...TestsRepaired`. A producer answer that worked but covered no new goal
  (judged once its repairs ended) makes the producer skip its targets until the coverage
  changes, so it asks for the next targets.
- **Uncovered code** (`targets.describe_uncovered_code`): when no target callable or property
  has an uncovered goal left, stall and producer queries ask with an `LLMOnlyIterationPrompt`
  whose `uncovered_code` lists the remaining goals per function (private helpers, special
  methods, nested functions, module-level code), to be reached through the callable API.
- **Target failures** (`target_failures.py`): `TargetFailureMemory` keeps the failure of the
  last all-failing answer per target (shown as `TargetDiagnosis.previous_failure` in the
  next prompt) and backs off a target after `llm_target_failure_limit` such answers in a
  row until its coverage changes (`LLMTargetsBackedOffFailing`).
- **Population tests** (`population_tests.py`): tests of the search an uncovered-targets
  prompt shows in its `### Existing tests` section, for the LLM to extend or vary.
  - `select_population_tests()`: with `prompt_population_tests` > 0, ranks population and
    archive tests that call or reach a target (targets without a problem card first; then
    callers, smallest fitness on an uncovered goal, fewer statements), up to N per query and
    about a quarter of `max_context_chars`. Each test is labelled with the target goals it
    covers and the one it nearly covers; raw `assert` statements are left out, and the
    statement that raised is wrapped in `pytest.raises` (later statements did not run).
  - Selected in `LLMOSAAlgorithm._diagnose_targets`, so initial, stall and async producer
    queries of LLMOSA and LLDYNAMOSA share it; carried in `TargetDiagnosis.population_tests`.
- **LLM seeding** (`llmseeding.py`): LLM-based constant and object pools
  - `parse_llm_constants()`: parses the answer to `ConstantPoolPrompt` (a dict literal,
    evaluated with `ast.literal_eval`) into a `ConstantPool`, capped per type.
  - `select_object_pool_types()`: picks the non-builtin parameter types of the SUT.
  - `build_object_pool()`: deserializes each `test_build_<i>_<k>` function of the answer to
    `ObjectPoolPrompt` on its own, executes it, and keeps working sequences in an
    `LLMObjectPool` that `TestFactory._create_or_reuse_var` reuses with
    `llm_object_pool_reuse_probability`.
  - Enabled by `enrich_constant_pool` / `enrich_object_pool`; LLMOSA and LLDYNAMOSA fill
    the pools right after `before_search_start()`, so the queries count against the
    search budget.

- **LLMCache** (`cache.py`): Hashed caching system
  - Correct, reproducible file-based caching under `~/.cache/pynguin/llm/`.
  - Keys on hashes computed from `RenderedRequest` values.
  - Enabled/disabled via `enable_response_caching` config.

## Subdirectories

### prompts/

Jinja2 prompt templates configured via YAML files:

- **Prompt** (`prompt.py`): Base prompt class loading YAML resources
  - Automatically loads configs from `resources/<prompt_name>.yaml`.
  - Performs runtime validation asserting that templates only use declared variables.
  - Renders strict Jinja2 messages (system and user prompt).

- **Prompt Configurations** (`resources/*.yaml`): YAML templates specifying:
  - `system_message_template`: System role prompt template.
  - `user_message_template`: User request prompt template.
  - `max_tokens` / `stop` overrides. Model and temperature come only from
    `config.configuration.large_language_model`; a prompt YAML cannot set them.

- **Prompt Subclasses**:
  - `TestCaseGenerationPrompt`
  - `AssertionGenerationPrompt`
  - `UncoveredTargetsPrompt`
  - `ConstantPoolPrompt` and `ObjectPoolPrompt` (LLM seeding)
  - `LocalSearchPrompt`
  - `ConversationRepairPrompt` (continues a conversation with the error its last answer caused)
  - `BaseInferencePrompt` -> `TypeInferencePrompt` and `TypeAndSubtypeInferencePrompt`

### parsing/

Parsing and transformation of LLM-generated code. The internal representation
is libcst-backed (`pynguin.testcase.testcase.TestCase`/`Statement`), so
deserialization is "parse + validate + normalize" rather than reconstructing a
separate statement class hierarchy or `VariableReference` graph.

- **deserializer.py**: Convert LLM-emitted source to Pynguin `TestCase` objects
  - `Disposition` (enum): how a single statement was handled; every statement
    is tagged with exactly one member (see `parsing/AGENTS.md`)
  - `ParseStatus` (enum): `OK` or `UNPARSEABLE`
  - `DeserializationResult` (dataclass): `test_cases`, `status: ParseStatus`,
    `counts: Counter[Disposition]`
  - `deserialize_code_to_testcases(test_file_contents, test_cluster, *,
    create_assertions=None) -> DeserializationResult`: runs `rewrite_tests()`,
    then libcst-parses the result and deserializes every top-level
    `test_*`/`seed_test_*` function; returns a result with `status=UNPARSEABLE`
    only if the rewritten source cannot be parsed as libcst at all
  - `CstStatementDeserializer(test_cluster, *, create_assertions)`: per-test-
    function parser (`deserialize_function`)
    - Resolves calls against `test_cluster.accessible_objects_under_test`
      (`GenericConstructor`/`GenericMethod`/`GenericFunction`)
    - Renames bound variables to fresh `var_N` names, consistently across
      both the binding statement's own target and all later references
    - Normalizes SUT imports/references to the canonical
      `<module_alias>.member` form; drops the import lines
    - Lifts supported `assert` shapes into `Assertion` objects via
      `parse_assertion()`
  - `parse_assertion(node, known_vars)`: module-level, shared with
    `pynguin.assertion.llmassertiongenerator`; supports bare-name,
    equality/`is`-with-literal, `isinstance`, `len(...) ==`, and `or`-split
    assert shapes

- **rewriter.py**: Rewrite LLM code to Pynguin format
  - `StmtRewriter`: AST transformer for code normalization
    - Extracts sub-expressions into variables (including hoisting literal
      list/dict/set/tuple elements into separate assignments)
    - Handles control flow (if, for, while, try)
    - Processes comprehensions and lambdas
    - Manages variable scoping
  - `TestClassRewriter`: Transform test classes
    - Extracts setUp variables
    - Removes `self` references
    - Converts class methods to standalone functions

- **helpers.py**: Utility functions (`unparse_test_case()` was removed;
  rendering now goes through `TestCase.to_code()`/`to_test_function()`)
  - `add_line_numbers()`: Add line numbers to code
  - `has_bound_variables()`: Check variable binding
  - `has_call()`: Detect function calls in AST

- **type_str_parser.py**: Parse type strings

## Key Features

### Caching System

The file-based cache reduces API costs and provides deterministic results:
- Cache location: `~/.cache/pynguin/llm/`
- Key hashing based on SHA-256 hash of `RenderedRequest` values
- Automatic cache hit detection
- Optional (configurable via `enable_response_caching`)

### Statistics Tracking

Comprehensive LLM usage tracking:
- Total API calls
- Input/output token counts
- Query time (nanoseconds)
- Responses without Python code
- Per-`Disposition` statement counts (admitted/dropped/assertion buckets)

### Code Transformation Pipeline

1. **LLM Output** → Extract Python code blocks
2. **Rewriting** → Normalize to Pynguin format
3. **Deserialization** → Convert to TestCase objects
4. **Integration** → Add to population as chromosomes

### Prompt Engineering

All prompts use TestGenAI persona:
- "Senior test automation engineer with ISTQB certificate"
- Focuses on boundary value analysis and corner cases
- Aims for high coverage

## Integration Points

### Configuration

Uses `config.configuration.large_language_model.*`:
- `model_name`: OpenAI model to use
- `temperature`: Sampling temperature
- `enable_response_caching`: Cache responses

### Test Cluster

Requires `TestCluster` for deserialization:
- Provides accessible objects under test
- Type system for inference
- Module context

### Statistics

Tracks to `RuntimeVariable` (the call, time and token totals are summed over all
`LLMAgent` instances of a run, each agent adding its usage since its last report):
- `TotalLLMCalls`
- `LLMQueryTime`
- `TotalLLMInputTokens`
- `TotalLLMOutputTokens`
- `TotalCodelessLLMResponses`
- `LLMAdmitted`
- `LLMAdmittedUnresolvedCall`
- `LLMAdmittedImport`
- `LLMAdmittedCompound`
- `LLMDroppedUnknownNames`
- `LLMDroppedUnsupportedShape`
- `LLMAssertionLifted`
- `LLMAssertionKeptRaw`
- `LLMAssertionDropped`
- `LLMImportNamesRepaired`
- `LLMImportNamesDropped`

## Debugging Support

Multiple output files for debugging:
- `llm_query_results.txt`: Raw LLM responses
- `rewritten_llm_test_cases.py`: After rewriting
- `deserializer_llm_test_cases.py`: After deserialization
- `prompt_info.txt`: Prompt-response log with timestamps

## Error Handling

- Graceful handling of parsing failures
- Partial test case extraction
- Fallback for missing objects
- Logging at multiple levels (debug, info, error)

## Dependencies

- `openai`: OpenAI Python client (optional)
- `ast`: Python AST manipulation
- `inspect`: Source code introspection
- Pynguin core: testcase, assertion, analyses modules

## Usage Flow

1. **Generate**: LLMAgent queries OpenAI with prompt
2. **Extract**: Extract Python code from markdown
3. **Rewrite**: Transform to Pynguin-compatible format
4. **Deserialize**: Parse into TestCase objects
5. **Integrate**: Add as chromosomes to population
6. **Evolve**: Use in evolutionary algorithm

## Related Modules

- `pynguin.ga`: Genetic algorithm integration
- `pynguin.testcase`: Test case representation
- `pynguin.assertion`: Assertion framework
- `pynguin.analyses.module`: Module analysis and TestCluster
