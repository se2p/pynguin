#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
import logging
import os
from pathlib import Path
from unittest.mock import patch

import pytest

import pynguin.configuration as config
from pynguin.configuration import StatisticsBackend
from pynguin.utils.configuration_writer import (
    PYNGUIN_CONFIG_TOML,
    PYNGUIN_CONFIG_TXT,
    convert_config_to_dict,
    extract_parameter_list_from_config,
    read_config_from_dict,
    write_configuration,
)


@pytest.fixture
def expected_toml(tmp_path):
    expected_toml = Path(tmp_path) / f"expected-{PYNGUIN_CONFIG_TOML}"
    expected = """project_path = ""
module_name = ""
algorithm = "RANDOM"
ignore_modules = []
ignore_methods = []
element_visibility = "PUBLIC"
subprocess = false
subprocess_if_recommended = true
use_master_worker = true
filesystem_isolation = false
check_forbidden_modules = true

[test_case_output]
output_path = ""
crash_path = ""
export_strategy = "PY_TEST"
max_length_test_case = 2500
assertion_generation = "MUTATION_ANALYSIS"
allow_stale_assertions = false
filter_assertions_in_subprocess = true
mutation_strategy = "FIRST_ORDER_MUTANTS"
mutation_order = 1
maximum_llm_assertion_time = -1
maximum_mutation_time = -1
maximum_mutants = -1
post_process = true
float_precision = 0.01
format_with_black = true
no_xfail = false
assertion_minimization = true

[statistics_output]
report_dir = "{REPORT_DIR}"
statistics_backend = "CSV"
timeline_interval = 1000000000
timeline_interpolation = true
output_variables = [ "TargetModule", "Coverage",]
configuration_id = ""
run_id = ""
project_name = ""
create_coverage_report = false
type_guess_top_n = 10
store_test_before_execution = false

[stopping]
maximum_search_time = -1
maximum_test_executions = -1
maximum_statement_executions = -1
maximum_slicing_time = 600
maximum_iterations = -1
maximum_test_execution_timeout = 5
maximum_module_execution_timeout = 5
maximum_coverage = 100
maximum_coverage_plateau = -1
minimum_coverage = 100
minimum_plateau_iterations = -1
maximum_memory = 3000
test_execution_time_per_statement = 1

[large_language_model]
api_key = ""
model_name = "gpt-4o-mini"
llm_url = ""
hybrid_initial_population = false
llm_test_case_percentage = 0.5
enable_response_caching = false
call_llm_for_uncovered_targets = false
llm_only_mode = "ONE_SHOT"
llm_only_example_tests = 3
tests_per_query = 0
problem_cards = [ "UNREACHED_CALLABLE", "BRANCH_POLARITY_GAP",]
max_problem_cards_per_target = 3
problem_card_cooldown = 0
prompt_population_tests = 0
coverage_threshold = 1
call_llm_on_stall_detection = false
stall_detection_window_seconds = 30
max_plateau_len = 25
llm_queries_per_stall = 1
max_llm_interventions = -1
min_remaining_budget_for_llm = 45
max_context_chars = 64000
context_representation = "SOURCE"
max_retries = 8
request_timeout = 30.0
max_request_time = 300.0
enable_thinking = false
temperature = 0.0
sampling_seed = false
cache_dir = "~/.cache/pynguin/llm"
logos_n_templates = 3
logos_placeholder_init = "DEFAULT"
logos_seeding_mode = "INITIAL"
logos_reinsertion_probability = 0.0
logos_escalation_enabled = false
logos_escalation_max_callables = 1
max_concurrency = 5
llm_mode = "sync"
async_producer = false
async_producer_delay = 0.0
trace_dir = ""
repair_attempts = 0
llm_target_failure_limit = 2
enrich_constant_pool = false
llm_constants_per_type = 20
llm_constant_reuse_probability = 0.5
enrich_object_pool = false
llm_object_pool_max_types = 10
llm_object_pool_sequences_per_type = 3
llm_object_pool_reuse_probability = 0.5

[mock_generation]
mock_generation_enabled = false
proxy_cache_url = ""
base_rules_cache_id = ""

[string_statement]
random_string_weight = 0.3
faker_string_weight = 0.3
fandango_string_weight = 0.4
fandango_faker_string_weight = 0.0
token_assembly_probability = 0.2
max_assembled_tokens = 4

[seeding]
seed = {SEED}
constant_seeding = true
initial_population_seeding = false
initial_population_data = ""
seeded_testcases_reuse_probability = 0.9
initial_population_mutations = 0
dynamic_constant_seeding = true
seeded_primitives_reuse_probability = 0.2
seeded_dynamic_values_reuse_probability = 0.6
seed_from_archive = false
seed_from_archive_probability = 0.2
seed_from_archive_mutations = 3
max_dynamic_length = 1000
max_dynamic_pool_size = 50

[type_inference]
type_inference_strategy = "TYPE_HINTS"
type_tracing = 0.0
subtype_inference = "NONE"
type_tracing_subtype_weight = 0.3
type_tracing_argument_type_weight = 0.5
type_tracing_attribute_weight = 0.2
typeevalpy_json_path = ""

[pynguinml]
ml_testing_enabled = false
constraints_path = ""
dtype_mapping_path = ""
constructor_function = ""
constructor_function_parameter = ""
max_ndim = 4
max_shape_dim = 4
ignore_constraints_probability = 0.25

[test_creation]
max_recursion = 10
max_delta = 20
max_int = 2048
string_length = 20
bytes_length = 20
collection_size = 5
collection_reference_probability = 0.5
track_collection_accesses = true
primitive_reuse_probability = 0.5
object_reuse_probability = 0.9
none_weight = 0
any_weight = 0
original_type_weight = 5
type_tracing_weight = 10
type_tracing_kept_guesses = 2
wrap_var_param_type_probability = 0.7
negate_type = 0.1
skip_optional_parameter_probability = 0.7
callable_argument_probability = 0.25
callable_invocation_probability = 0.25
max_attempts = 1000
insertion_uut = 0.5
max_size = 100
use_random_object_for_call = 0.0
generate_field_statements = false
generate_property_statements = true

[generator_selection]
generator_selection_algorithm = "RANK_SELECTION"
generator_selection_bias = 1.7
generator_any_distance = 30
generator_not_constructor_penalty = 10.0
generator_param_penalty = 1.0
generator_hierarchy_penalty = 1.0
generator_any_type_penalty = 100.0

[search_algorithm]
min_initial_tests = 1
max_initial_tests = 10
population = 10
chromosome_length = 48
coverage_metrics = [ "BRANCH",]
chop_max_length = true
elite = 1
crossover_rate = 0.648
test_insertion_probability = 0.1
test_delete_probability = 0.3333333333333333
test_change_probability = 0.3333333333333333
test_insert_probability = 0.3333333333333333
statement_insertion_probability = 0.5
random_perturbation = 0.2
change_parameter_probability = 0.1
change_statement_type_probability = 0.05
tournament_size = 4
rank_bias = 1.68
selection = "RANK_SELECTION"
use_archive = false
filter_covered_targets_from_test_cluster = false
number_of_mutations = 3
llm_blend_goal_crossovers = 0
llm_blend_mutants = 0
llm_blend_tournament_crossovers = 0
llm_blend_max_evaluations = 0
llm_blend_keep_raw = true
llm_lineage_elitism_generations = 0
llm_lineage_elitism_max_fraction = 0.1
speciation = false
speciation_track_only = false
speciation_metric = "METHOD_CALL_JACCARD"
speciation_threshold = 0.5
speciation_max_species_share = 1.0
speciation_min_survivors = 0
speciation_newborn_protection = 0
speciation_restrict_mating = false
speciation_fitness_sharing = false

[mio]
exploitation_starts_at_percent = 0.5

[random]
max_sequence_length = 10
max_sequences_combined = 10

[island]
num_islands = 1
migration_strategy = "DISABLED"
periodic_migration_frequency = 5
periodic_migration_size = 5
migrant_selection_policy = "RANDOM"
migrant_rank_bias = 2.0
population_allocation = "FULL_PER_ISLAND"
island_id = -1

[llm_worker]
enabled = false
max_in_flight_requests = 1
immigration_routing = "TARGETED"
cost_per_1k_input_tokens = 0.0
cost_per_1k_output_tokens = 0.0

[to_cover]
only_cover = []
only_cover_line_ranges = []
no_cover = []
enable_inline_pynguin_no_cover = true
enable_inline_pragma_no_cover = true

[llm_refinement]
enabled = false
max_repair_iterations = 2
request_timeout = 180.0
save_original = true
save_refined = true
enable_dependency_context = false
enable_usage_examples = false
max_dependencies = 10
max_usage_examples = 3
enable_mutation_strengthening = false
max_mutation_iterations = 3
mutation_granularity = "full_module"
max_mutants_per_prompt = 15
max_surviving_mutants = 50
refinement_granularity = "combined"

[local_search]
local_search = true
local_search_same_datatype = true
local_search_different_datatype = false
local_search_llm = false
local_search_primitives = true
local_search_collections = false
local_search_complex_objects = false
local_search_probability = 0.02
local_search_time = 5000
ls_int_delta_increasing_factor = 2
ls_string_random_mutation_count = 10
ls_random_parametrized_statement_call_count = 10
ls_max_different_type_mutations = 10
ls_different_type_primitive_probability = 0.3
ls_different_type_collection_probability = 0.3
ls_dict_max_insertions = 10
ls_llm_whole_module = false

[test_case_output.minimization]
test_case_minimization_strategy = "CASE"
test_case_minimization_direction = "BACKWARD"

[mio.initial_config]
number_of_tests_per_target = 10
random_test_or_from_archive_probability = 0.5
number_of_mutations = 1

[mio.focused_config]
number_of_tests_per_target = 1
random_test_or_from_archive_probability = 0.0
number_of_mutations = 10
"""
    expected = expected.replace("{REPORT_DIR}", str(tmp_path))
    expected = expected.replace("{SEED}", str(config.configuration.seeding.seed))
    expected_toml.write_text(expected)
    return expected_toml


@pytest.fixture
def expected_txt(tmp_path):
    expected_txt = Path(tmp_path) / f"expected-{PYNGUIN_CONFIG_TXT}"
    expected = """("Configuration(project_path='', module_name='', "
 "test_case_output=TestCaseOutputConfiguration(output_path='', crash_path='', "
 "export_strategy=<ExportStrategy.PY_TEST: 'PY_TEST'>, "
 'max_length_test_case=2500, '
 'assertion_generation=<AssertionGenerator.MUTATION_ANALYSIS: '
 "'MUTATION_ANALYSIS'>, allow_stale_assertions=False, "
 'filter_assertions_in_subprocess=True, '
 'mutation_strategy=<MutationStrategy.FIRST_ORDER_MUTANTS: '
 "'FIRST_ORDER_MUTANTS'>, mutation_order=1, maximum_llm_assertion_time=-1, "
 'maximum_mutation_time=-1, maximum_mutants=-1, post_process=True, '
 'minimization=Minimization(test_case_minimization_strategy=<MinimizationStrategy.CASE: '
 "'CASE'>, test_case_minimization_direction=<MinimizationDirection.BACKWARD: "
 "'BACKWARD'>), float_precision=0.01, format_with_black=True, no_xfail=False, "
 "assertion_minimization=True), algorithm=<Algorithm.RANDOM: 'RANDOM'>, "
 "statistics_output=StatisticsOutputConfiguration(report_dir='{REPORT_DIR}', "
 "statistics_backend=<StatisticsBackend.CSV: 'CSV'>, "
 'timeline_interval=1000000000, timeline_interpolation=True, '
 "output_variables=[TargetModule, Coverage], configuration_id='', run_id='', "
 "project_name='', create_coverage_report=False, type_guess_top_n=10, "
 'store_test_before_execution=False), '
 'stopping=StoppingConfiguration(maximum_search_time=-1, '
 'maximum_test_executions=-1, maximum_statement_executions=-1, '
 'maximum_slicing_time=600, maximum_iterations=-1, '
 'maximum_test_execution_timeout=5, maximum_module_execution_timeout=5, '
 'maximum_coverage=100, maximum_coverage_plateau=-1, minimum_coverage=100, '
 'minimum_plateau_iterations=-1, maximum_memory=3000, '
 'test_execution_time_per_statement=1), '
 "large_language_model=LLMConfiguration(api_key='', model_name='gpt-4o-mini', "
 "llm_url='', hybrid_initial_population=False, llm_test_case_percentage=0.5, "
 'enable_response_caching=False, call_llm_for_uncovered_targets=False, '
 "llm_only_mode=<LLMOnlyMode.ONE_SHOT: 'ONE_SHOT'>, llm_only_example_tests=3, "
 'tests_per_query=0, problem_cards=[<ProblemCardType.UNREACHED_CALLABLE: '
 "'UNREACHED_CALLABLE'>, <ProblemCardType.BRANCH_POLARITY_GAP: "
 "'BRANCH_POLARITY_GAP'>], max_problem_cards_per_target=3, "
 'problem_card_cooldown=0, prompt_population_tests=0, coverage_threshold=1, '
 'call_llm_on_stall_detection=False, stall_detection_window_seconds=30, '
 'max_plateau_len=25, llm_queries_per_stall=1, max_llm_interventions=-1, '
 'min_remaining_budget_for_llm=45, max_context_chars=64000, '
 "context_representation=<ContextRepresentation.SOURCE: 'SOURCE'>, "
 'max_retries=8, request_timeout=30.0, max_request_time=300.0, '
 'enable_thinking=False, temperature=0.0, sampling_seed=False, '
 "cache_dir='~/.cache/pynguin/llm', logos_n_templates=3, "
 "logos_placeholder_init=<LogosPlaceholderInit.DEFAULT: 'DEFAULT'>, "
 "logos_seeding_mode=<LogosSeedingMode.INITIAL: 'INITIAL'>, "
 'logos_reinsertion_probability=0.0, logos_escalation_enabled=False, '
 'logos_escalation_max_callables=1, max_concurrency=5, llm_mode=<LLMMode.SYNC: '
 "'sync'>, async_producer=False, async_producer_delay=0.0, trace_dir='', "
 'repair_attempts=0, llm_target_failure_limit=2, enrich_constant_pool=False, '
 'llm_constants_per_type=20, llm_constant_reuse_probability=0.5, '
 'enrich_object_pool=False, llm_object_pool_max_types=10, '
 'llm_object_pool_sequences_per_type=3, '
 'llm_object_pool_reuse_probability=0.5), '
 'mock_generation=MockGenerationConfiguration(mock_generation_enabled=False, '
 "proxy_cache_url='', base_rules_cache_id=''), "
 'string_statement=StringStatementConfiguration(random_string_weight=0.3, '
 'faker_string_weight=0.3, fandango_string_weight=0.4, '
 'fandango_faker_string_weight=0.0, token_assembly_probability=0.2, '
 'max_assembled_tokens=4), '
 'seeding=SeedingConfiguration(seed={SEED}, '
 'constant_seeding=True, initial_population_seeding=False, '
 "initial_population_data='', seeded_testcases_reuse_probability=0.9, "
 'initial_population_mutations=0, dynamic_constant_seeding=True, '
 'seeded_primitives_reuse_probability=0.2, '
 'seeded_dynamic_values_reuse_probability=0.6, seed_from_archive=False, '
 'seed_from_archive_probability=0.2, seed_from_archive_mutations=3, '
 'max_dynamic_length=1000, max_dynamic_pool_size=50), '
 'type_inference=TypeInferenceConfiguration(type_inference_strategy=<TypeInferenceStrategy.TYPE_HINTS: '
 "'TYPE_HINTS'>, type_tracing=0.0, "
 "subtype_inference=<SubtypeInferenceStrategy.NONE: 'NONE'>, "
 'type_tracing_subtype_weight=0.3, type_tracing_argument_type_weight=0.5, '
 "type_tracing_attribute_weight=0.2, typeevalpy_json_path=''), "
 'pynguinml=PynguinMLConfiguration(ml_testing_enabled=False, '
 "constraints_path='', dtype_mapping_path='', constructor_function='', "
 "constructor_function_parameter='', max_ndim=4, max_shape_dim=4, "
 'ignore_constraints_probability=0.25), '
 'test_creation=TestCreationConfiguration(max_recursion=10, max_delta=20, '
 'max_int=2048, string_length=20, bytes_length=20, collection_size=5, '
 'collection_reference_probability=0.5, track_collection_accesses=True, '
 'primitive_reuse_probability=0.5, object_reuse_probability=0.9, '
 'none_weight=0, any_weight=0, original_type_weight=5, type_tracing_weight=10, '
 'type_tracing_kept_guesses=2, wrap_var_param_type_probability=0.7, '
 'negate_type=0.1, skip_optional_parameter_probability=0.7, '
 'callable_argument_probability=0.25, callable_invocation_probability=0.25, '
 'max_attempts=1000, insertion_uut=0.5, max_size=100, '
 'use_random_object_for_call=0.0, generate_field_statements=False, '
 'generate_property_statements=True), '
 'generator_selection=GeneratorSelectionConfiguration(generator_selection_algorithm=<Selection.RANK_SELECTION: '
 "'RANK_SELECTION'>, generator_selection_bias=1.7, generator_any_distance=30, "
 'generator_not_constructor_penalty=10.0, generator_param_penalty=1.0, '
 'generator_hierarchy_penalty=1.0, generator_any_type_penalty=100.0), '
 'search_algorithm=SearchAlgorithmConfiguration(min_initial_tests=1, '
 'max_initial_tests=10, population=10, chromosome_length=48, '
 "coverage_metrics=[<CoverageMetric.BRANCH: 'BRANCH'>], chop_max_length=True, "
 'elite=1, crossover_rate=0.648, test_insertion_probability=0.1, '
 'test_delete_probability=0.3333333333333333, '
 'test_change_probability=0.3333333333333333, '
 'test_insert_probability=0.3333333333333333, '
 'statement_insertion_probability=0.5, random_perturbation=0.2, '
 'change_parameter_probability=0.1, change_statement_type_probability=0.05, '
 'tournament_size=4, rank_bias=1.68, selection=<Selection.RANK_SELECTION: '
 "'RANK_SELECTION'>, use_archive=False, "
 'filter_covered_targets_from_test_cluster=False, number_of_mutations=3, '
 'llm_blend_goal_crossovers=0, llm_blend_mutants=0, '
 'llm_blend_tournament_crossovers=0, llm_blend_max_evaluations=0, '
 'llm_blend_keep_raw=True, llm_lineage_elitism_generations=0, '
 'llm_lineage_elitism_max_fraction=0.1, speciation=False, '
 'speciation_track_only=False, '
 'speciation_metric=<SpeciationMetric.METHOD_CALL_JACCARD: '
 "'METHOD_CALL_JACCARD'>, speciation_threshold=0.5, "
 'speciation_max_species_share=1.0, speciation_min_survivors=0, '
 'speciation_newborn_protection=0, speciation_restrict_mating=False, '
 'speciation_fitness_sharing=False), '
 'mio=MIOConfiguration(initial_config=MIOPhaseConfiguration(number_of_tests_per_target=10, '
 'random_test_or_from_archive_probability=0.5, number_of_mutations=1), '
 'focused_config=MIOPhaseConfiguration(number_of_tests_per_target=1, '
 'random_test_or_from_archive_probability=0.0, number_of_mutations=10), '
 'exploitation_starts_at_percent=0.5), '
 'random=RandomConfiguration(max_sequence_length=10, '
 'max_sequences_combined=10), island=IslandConfiguration(num_islands=1, '
 "migration_strategy=<MigrationStrategy.DISABLED: 'DISABLED'>, "
 'periodic_migration_frequency=5, periodic_migration_size=5, '
 "migrant_selection_policy=<MigrantSelectionPolicy.RANDOM: 'RANDOM'>, "
 'migrant_rank_bias=2.0, '
 'population_allocation=<PopulationAllocation.FULL_PER_ISLAND: '
 "'FULL_PER_ISLAND'>, island_id=-1), "
 'llm_worker=LLMWorkerConfiguration(enabled=False, max_in_flight_requests=1, '
 "immigration_routing=<ImmigrationRouting.TARGETED: 'TARGETED'>, "
 'cost_per_1k_input_tokens=0.0, cost_per_1k_output_tokens=0.0), '
 'to_cover=ToCoverConfiguration(only_cover=[], only_cover_line_ranges=[], '
 'no_cover=[], enable_inline_pynguin_no_cover=True, '
 'enable_inline_pragma_no_cover=True), '
 'llm_refinement=LLMRefinementConfiguration(enabled=False, '
 'max_repair_iterations=2, max_tests=None, request_timeout=180.0, '
 'save_original=True, save_refined=True, enable_dependency_context=False, '
 'enable_usage_examples=False, max_dependencies=10, max_usage_examples=3, '
 'enable_mutation_strengthening=False, max_mutation_iterations=3, '
 'mutation_granularity=<MutationStrengtheningGranularity.FULL_MODULE: '
 "'full_module'>, max_mutants_per_prompt=15, max_surviving_mutants=50, "
 "refinement_granularity=<RefinementGranularity.COMBINED: 'combined'>), "
 'ignore_modules=[], ignore_methods=[], '
 "element_visibility=<ElementVisibility.PUBLIC: 'PUBLIC'>, subprocess=False, "
 'subprocess_if_recommended=True, '
 'local_search=LocalSearchConfiguration(local_search=True, '
 'local_search_same_datatype=True, local_search_different_datatype=False, '
 'local_search_llm=False, local_search_primitives=True, '
 'local_search_collections=False, local_search_complex_objects=False, '
 'local_search_probability=0.02, local_search_time=5000, '
 'ls_int_delta_increasing_factor=2, ls_string_random_mutation_count=10, '
 'ls_random_parametrized_statement_call_count=10, '
 'ls_max_different_type_mutations=10, '
 'ls_different_type_primitive_probability=0.3, '
 'ls_different_type_collection_probability=0.3, ls_dict_max_insertions=10, '
 'ls_llm_whole_module=False), use_master_worker=True, '
 'filesystem_isolation=False, check_forbidden_modules=True)')"""  # noqa:E501
    expected = expected.replace("{REPORT_DIR}", str(tmp_path))
    expected = expected.replace("{SEED}", str(config.configuration.seeding.seed))
    expected_txt.write_text(expected)
    return expected_txt


@pytest.fixture
def expected_parameters() -> str:
    return """--algorithm
RANDOM
--check_forbidden_modules
True
--element_visibility
PUBLIC
--filesystem_isolation
False
--generator_selection.generator_any_distance
30
--generator_selection.generator_any_type_penalty
100.0
--generator_selection.generator_hierarchy_penalty
1.0
--generator_selection.generator_not_constructor_penalty
10.0
--generator_selection.generator_param_penalty
1.0
--generator_selection.generator_selection_algorithm
RANK_SELECTION
--generator_selection.generator_selection_bias
1.7
--island.island_id
-1
--island.migrant_rank_bias
2.0
--island.migrant_selection_policy
RANDOM
--island.migration_strategy
DISABLED
--island.num_islands
1
--island.periodic_migration_frequency
5
--island.periodic_migration_size
5
--island.population_allocation
FULL_PER_ISLAND
--large_language_model.async_producer
False
--large_language_model.async_producer_delay
0.0
--large_language_model.cache_dir
~/.cache/pynguin/llm
--large_language_model.call_llm_for_uncovered_targets
False
--large_language_model.call_llm_on_stall_detection
False
--large_language_model.context_representation
SOURCE
--large_language_model.coverage_threshold
1
--large_language_model.enable_response_caching
False
--large_language_model.enable_thinking
False
--large_language_model.enrich_constant_pool
False
--large_language_model.enrich_object_pool
False
--large_language_model.hybrid_initial_population
False
--large_language_model.llm_constant_reuse_probability
0.5
--large_language_model.llm_constants_per_type
20
--large_language_model.llm_mode
SYNC
--large_language_model.llm_object_pool_max_types
10
--large_language_model.llm_object_pool_reuse_probability
0.5
--large_language_model.llm_object_pool_sequences_per_type
3
--large_language_model.llm_only_example_tests
3
--large_language_model.llm_only_mode
ONE_SHOT
--large_language_model.llm_queries_per_stall
1
--large_language_model.llm_target_failure_limit
2
--large_language_model.llm_test_case_percentage
0.5
--large_language_model.logos_escalation_enabled
False
--large_language_model.logos_escalation_max_callables
1
--large_language_model.logos_n_templates
3
--large_language_model.logos_placeholder_init
DEFAULT
--large_language_model.logos_reinsertion_probability
0.0
--large_language_model.logos_seeding_mode
INITIAL
--large_language_model.max_concurrency
5
--large_language_model.max_context_chars
64000
--large_language_model.max_llm_interventions
-1
--large_language_model.max_plateau_len
25
--large_language_model.max_problem_cards_per_target
3
--large_language_model.max_request_time
300.0
--large_language_model.max_retries
8
--large_language_model.min_remaining_budget_for_llm
45
--large_language_model.model_name
gpt-4o-mini
--large_language_model.problem_card_cooldown
0
--large_language_model.problem_cards
UNREACHED_CALLABLE
BRANCH_POLARITY_GAP
--large_language_model.prompt_population_tests
0
--large_language_model.repair_attempts
0
--large_language_model.request_timeout
30.0
--large_language_model.sampling_seed
False
--large_language_model.stall_detection_window_seconds
30
--large_language_model.temperature
0.0
--large_language_model.tests_per_query
0
--llm_refinement.enable_dependency_context
False
--llm_refinement.enable_mutation_strengthening
False
--llm_refinement.enable_usage_examples
False
--llm_refinement.enabled
False
--llm_refinement.max_dependencies
10
--llm_refinement.max_mutants_per_prompt
15
--llm_refinement.max_mutation_iterations
3
--llm_refinement.max_repair_iterations
2
--llm_refinement.max_surviving_mutants
50
--llm_refinement.max_tests
None
--llm_refinement.max_usage_examples
3
--llm_refinement.mutation_granularity
FULL_MODULE
--llm_refinement.refinement_granularity
COMBINED
--llm_refinement.request_timeout
180.0
--llm_refinement.save_original
True
--llm_refinement.save_refined
True
--llm_worker.cost_per_1k_input_tokens
0.0
--llm_worker.cost_per_1k_output_tokens
0.0
--llm_worker.enabled
False
--llm_worker.immigration_routing
TARGETED
--llm_worker.max_in_flight_requests
1
--local_search.local_search
True
--local_search.local_search_collections
False
--local_search.local_search_complex_objects
False
--local_search.local_search_different_datatype
False
--local_search.local_search_llm
False
--local_search.local_search_primitives
True
--local_search.local_search_probability
0.02
--local_search.local_search_same_datatype
True
--local_search.local_search_time
5000
--local_search.ls_dict_max_insertions
10
--local_search.ls_different_type_collection_probability
0.3
--local_search.ls_different_type_primitive_probability
0.3
--local_search.ls_int_delta_increasing_factor
2
--local_search.ls_llm_whole_module
False
--local_search.ls_max_different_type_mutations
10
--local_search.ls_random_parametrized_statement_call_count
10
--local_search.ls_string_random_mutation_count
10
--mio.exploitation_starts_at_percent
0.5
--mio.focused_config.number_of_mutations
10
--mio.focused_config.number_of_tests_per_target
1
--mio.focused_config.random_test_or_from_archive_probability
0.0
--mio.initial_config.number_of_mutations
1
--mio.initial_config.number_of_tests_per_target
10
--mio.initial_config.random_test_or_from_archive_probability
0.5
--mock_generation.mock_generation_enabled
False
--module_name
dummy
--project_path
/tmp
--pynguinml.ignore_constraints_probability
0.25
--pynguinml.max_ndim
4
--pynguinml.max_shape_dim
4
--pynguinml.ml_testing_enabled
False
--random.max_sequence_length
10
--random.max_sequences_combined
10
--search_algorithm.change_parameter_probability
0.1
--search_algorithm.change_statement_type_probability
0.05
--search_algorithm.chop_max_length
True
--search_algorithm.chromosome_length
48
--search_algorithm.coverage_metrics
BRANCH
--search_algorithm.crossover_rate
0.648
--search_algorithm.elite
1
--search_algorithm.filter_covered_targets_from_test_cluster
False
--search_algorithm.llm_blend_goal_crossovers
0
--search_algorithm.llm_blend_keep_raw
True
--search_algorithm.llm_blend_max_evaluations
0
--search_algorithm.llm_blend_mutants
0
--search_algorithm.llm_blend_tournament_crossovers
0
--search_algorithm.llm_lineage_elitism_generations
0
--search_algorithm.llm_lineage_elitism_max_fraction
0.1
--search_algorithm.max_initial_tests
10
--search_algorithm.min_initial_tests
1
--search_algorithm.number_of_mutations
3
--search_algorithm.population
10
--search_algorithm.random_perturbation
0.2
--search_algorithm.rank_bias
1.68
--search_algorithm.selection
RANK_SELECTION
--search_algorithm.speciation
False
--search_algorithm.speciation_fitness_sharing
False
--search_algorithm.speciation_max_species_share
1.0
--search_algorithm.speciation_metric
METHOD_CALL_JACCARD
--search_algorithm.speciation_min_survivors
0
--search_algorithm.speciation_newborn_protection
0
--search_algorithm.speciation_restrict_mating
False
--search_algorithm.speciation_threshold
0.5
--search_algorithm.speciation_track_only
False
--search_algorithm.statement_insertion_probability
0.5
--search_algorithm.test_change_probability
0.3333333333333333
--search_algorithm.test_delete_probability
0.3333333333333333
--search_algorithm.test_insert_probability
0.3333333333333333
--search_algorithm.test_insertion_probability
0.1
--search_algorithm.tournament_size
4
--search_algorithm.use_archive
False
--seeding.constant_seeding
True
--seeding.dynamic_constant_seeding
True
--seeding.initial_population_mutations
0
--seeding.initial_population_seeding
False
--seeding.max_dynamic_length
1000
--seeding.max_dynamic_pool_size
50
--seeding.seed
12345
--seeding.seed_from_archive
False
--seeding.seed_from_archive_mutations
3
--seeding.seed_from_archive_probability
0.2
--seeding.seeded_dynamic_values_reuse_probability
0.6
--seeding.seeded_primitives_reuse_probability
0.2
--seeding.seeded_testcases_reuse_probability
0.9
--statistics_output.create_coverage_report
False
--statistics_output.output_variables
TargetModule
Coverage
--statistics_output.report_dir
pynguin-report
--statistics_output.statistics_backend
CSV
--statistics_output.store_test_before_execution
False
--statistics_output.timeline_interpolation
True
--statistics_output.timeline_interval
1000000000
--statistics_output.type_guess_top_n
10
--stopping.maximum_coverage
100
--stopping.maximum_coverage_plateau
-1
--stopping.maximum_iterations
-1
--stopping.maximum_memory
3000
--stopping.maximum_module_execution_timeout
5
--stopping.maximum_search_time
-1
--stopping.maximum_slicing_time
600
--stopping.maximum_statement_executions
-1
--stopping.maximum_test_execution_timeout
5
--stopping.maximum_test_executions
-1
--stopping.minimum_coverage
100
--stopping.minimum_plateau_iterations
-1
--stopping.test_execution_time_per_statement
1
--string_statement.faker_string_weight
0.3
--string_statement.fandango_faker_string_weight
0.0
--string_statement.fandango_string_weight
0.4
--string_statement.max_assembled_tokens
4
--string_statement.random_string_weight
0.3
--string_statement.token_assembly_probability
0.2
--subprocess
False
--subprocess_if_recommended
True
--test_case_output.allow_stale_assertions
False
--test_case_output.assertion_generation
MUTATION_ANALYSIS
--test_case_output.assertion_minimization
True
--test_case_output.export_strategy
PY_TEST
--test_case_output.filter_assertions_in_subprocess
True
--test_case_output.float_precision
0.01
--test_case_output.format_with_black
True
--test_case_output.max_length_test_case
2500
--test_case_output.maximum_llm_assertion_time
-1
--test_case_output.maximum_mutants
-1
--test_case_output.maximum_mutation_time
-1
--test_case_output.minimization.test_case_minimization_direction
BACKWARD
--test_case_output.minimization.test_case_minimization_strategy
CASE
--test_case_output.mutation_order
1
--test_case_output.mutation_strategy
FIRST_ORDER_MUTANTS
--test_case_output.no_xfail
False
--test_case_output.post_process
True
--test_creation.any_weight
0
--test_creation.bytes_length
20
--test_creation.callable_argument_probability
0.25
--test_creation.callable_invocation_probability
0.25
--test_creation.collection_reference_probability
0.5
--test_creation.collection_size
5
--test_creation.generate_field_statements
False
--test_creation.generate_property_statements
True
--test_creation.insertion_uut
0.5
--test_creation.max_attempts
1000
--test_creation.max_delta
20
--test_creation.max_int
2048
--test_creation.max_recursion
10
--test_creation.max_size
100
--test_creation.negate_type
0.1
--test_creation.none_weight
0
--test_creation.object_reuse_probability
0.9
--test_creation.original_type_weight
5
--test_creation.primitive_reuse_probability
0.5
--test_creation.skip_optional_parameter_probability
0.7
--test_creation.string_length
20
--test_creation.track_collection_accesses
True
--test_creation.type_tracing_kept_guesses
2
--test_creation.type_tracing_weight
10
--test_creation.use_random_object_for_call
0.0
--test_creation.wrap_var_param_type_probability
0.7
--to_cover.enable_inline_pragma_no_cover
True
--to_cover.enable_inline_pynguin_no_cover
True
--type_inference.subtype_inference
NONE
--type_inference.type_inference_strategy
TYPE_HINTS
--type_inference.type_tracing
0.0
--type_inference.type_tracing_argument_type_weight
0.5
--type_inference.type_tracing_attribute_weight
0.2
--type_inference.type_tracing_subtype_weight
0.3
--use_master_worker
True"""


def expected_parameter_list() -> list[str]:
    parameter_list: list[str] = [
        "--project_path /tmp",
        "--module_name dummy",
        "--export_strategy PY_TEST",
        "--max_length_test_case 2500",
        "--assertion_generation MUTATION_ANALYSIS",
        "--allow_stale_assertions False",
        "--any_weight 0",
        "--mutation_strategy FIRST_ORDER_MUTANTS",
        "--mutation_order 1",
        "--post_process True",
        "--minimization.test_case_minimization_direction BACKWARD",
        "--minimization.test_case_minimization_strategy CASE",
        "--float_precision 0.01",
        "--format_with_black True",
        "--algorithm RANDOM",  # as defined in tests/conftest.py
        "--report_dir pynguin-report",
        "--statistics_backend CSV",
        "--timeline_interval 1000000000",
        "--timeline_interpolation True",
        "--coverage_metrics BRANCH",
        "--output_variables TargetModule\nCoverage",
        "--create_coverage_report False",
        "--type_guess_top_n 10",
        "--maximum_search_time -1",
        "--maximum_test_executions -1",
        "--maximum_statement_executions -1",
        "--maximum_slicing_time 600",
        "--maximum_iterations -1",
        "--maximum_memory 3000",
        "--maximum_test_execution_timeout 5",
        "--maximum_coverage 100",
        "--maximum_coverage_plateau -1",
        "--minimum_coverage 100",
        "--minimum_plateau_iterations -1",
        "--ml_testing_enabled False",
        "--test_execution_time_per_statement 1",
        "--seed 12345",
        "--constant_seeding True",
        "--initial_population_seeding False",
        "--seeded_testcases_reuse_probability 0.9",
        "--initial_population_mutations 0",
        "--dynamic_constant_seeding True",
        "--seeded_primitives_reuse_probability 0.2",
        "--seeded_dynamic_values_reuse_probability 0.6",
        "--seed_from_archive False",
        "--seed_from_archive_probability 0.2",
        "--seed_from_archive_mutations 3",
        "--max_dynamic_length 1000",
        "--max_dynamic_pool_size 50",
        "--type_inference_strategy TYPE_HINTS",
        "--type_tracing 0.0",
        "--max_recursion 10",
        "--max_delta 20",
        "--max_int 2048",
        "--string_length 20",
        "--subprocess False",
        "--subprocess_if_recommended True",
        "--subtype_inference NONE",
        "--bytes_length 20",
        "--collection_size 5",
        "--collection_reference_probability 0.5",
        "--primitive_reuse_probability 0.5",
        "--object_reuse_probability 0.9",
        "--none_weight 0",
        "--original_type_weight 5",
        "--type_tracing_weight 10",
        "--type_tracing_argument_type_weight 0.5",
        "--type_tracing_attribute_weight 0.2",
        "--type_tracing_kept_guesses 2",
        "--type_tracing_subtype_weight 0.3",
        "--wrap_var_param_type_probability 0.7",
        "--negate_type 0.1",
        "--skip_optional_parameter_probability 0.7",
        "--max_attempts 1000",
        "--insertion_uut 0.5",
        "--max_size 100",
        "--use_random_object_for_call 0.0",
        "--min_initial_tests 1",
        "--max_initial_tests 10",
        "--population 10",
        "--chromosome_length 48",
        "--chop_max_length True",
        "--elite 1",
        "--enable_inline_pragma_no_cover True",
        "--enable_inline_pynguin_no_cover True",
        "--crossover_rate 0.648",
        "--test_insertion_probability 0.1",
        "--test_delete_probability 0.3333333333333333",
        "--test_change_probability 0.3333333333333333",
        "--test_insert_probability 0.3333333333333333",
        "--statement_insertion_probability 0.5",
        "--random_perturbation 0.2",
        "--change_parameter_probability 0.1",
        "--tournament_size 4",
        "--rank_bias 1.68",
        "--selection RANK_SELECTION",
        "--generator_selection_algorithm RANK_SELECTION",
        "--generator_selection_bias 1.7",
        "--generator_any_distance 30",
        "--generator_not_constructor_penalty 10.0",
        "--generator_param_penalty 1.0",
        "--generator_hierarchy_penalty 1.0",
        "--generator_any_type_penalty 100.0",
        "--use_archive False",
        "--filter_covered_targets_from_test_cluster False",
        "--number_of_mutations 3",
        "--llm_blend_goal_crossovers 0",
        "--llm_blend_mutants 0",
        "--llm_blend_tournament_crossovers 0",
        "--llm_blend_max_evaluations 0",
        "--llm_blend_keep_raw True",
        "--llm_lineage_elitism_generations 0",
        "--llm_lineage_elitism_max_fraction 0.1",
        "--exploitation_starts_at_percent 0.5",
        "--initial_config.number_of_tests_per_target 10",
        "--initial_config.random_test_or_from_archive_probability 0.5",
        "--initial_config.number_of_mutations 1",
        "--focused_config.number_of_tests_per_target 1",
        "--focused_config.random_test_or_from_archive_probability 0.0",
        "--focused_config.number_of_mutations 10",
        "--max_sequence_length 10",
        "--max_sequences_combined 10",
        "--model_name gpt-4o-mini",
        "--temperature 0.8",
        "--hybrid_initial_population False",
        "--random_string_weight 0.3",
        "--faker_string_weight 0.3",
        "--fandango_string_weight 0.4",
        "--fandango_faker_string_weight 0.0",
        "--token_assembly_probability 0.2",
        "--max_assembled_tokens 4",
        "--llm_test_case_percentage 0.5",
        "--enable_response_caching False",
        "--call_llm_for_uncovered_targets False",
        "--llm_only_example_tests 3",
        "--tests_per_query 0",
        "--coverage_threshold 1",
        "--call_llm_on_stall_detection False",
        "--max_plateau_len 25",
        "--max_llm_interventions -1",
        "--max_ndim 4",
        "--max_shape_dim 4",
        "--ignore_constraints_probability 0.25",
        "--api_key " + os.getenv("OPENAI_API_KEY", ""),
        "--ls_dict_max_insertions 10",
        "--ls_different_type_collection_probability 0.3",
        "--ls_different_type_primitive_probability 0.3",
        "--ls_int_delta_increasing_factor 2",
        "--ls_llm_whole_module False",
        "--local_search True",
        "--local_search_collections False",
        "--local_search_complex_objects False",
        "--local_search_different_datatype False",
        "--local_search_llm False",
        "--local_search_primitives True",
        "--local_search_probability 0.02",
        "--local_search_same_datatype True",
        "--local_search_time 5000",
        "--ls_max_different_type_mutations 10",
        "--ls_random_parametrized_statement_call_count 10",
        "--ls_string_random_mutation_count 10",
    ]
    return sorted(parameter_list)


def test_write_configuration(expected_toml, expected_txt, tmp_path):
    config.configuration.statistics_output.statistics_backend = StatisticsBackend.CSV
    config.configuration.statistics_output.report_dir = str(tmp_path)

    write_configuration()

    toml_path = Path(config.configuration.statistics_output.report_dir) / PYNGUIN_CONFIG_TOML
    assert toml_path.exists()
    assert toml_path.read_text() == expected_toml.read_text()

    txt_path = Path(config.configuration.statistics_output.report_dir) / PYNGUIN_CONFIG_TXT
    assert txt_path.exists()
    assert txt_path.read_text() == expected_txt.read_text()


@pytest.mark.parametrize(
    "input_value, expected_output",
    [
        ({"key": "value"}, {"key": "value"}),
        (["item1", "item2"], ["item1", "item2"]),
        (StatisticsBackend.CSV, "CSV"),
        (123, 123),
        ("string", "string"),
        (None, None),
    ],
)
def test_convert_config_to_dict(input_value, expected_output):
    assert convert_config_to_dict(input_value) == expected_output


def test_convert_object_with_dict():
    class CustomConfig:
        def __init__(self):
            self.option = "value"

    obj = CustomConfig()
    expected_output = {"option": "value"}

    assert convert_config_to_dict(obj) == expected_output


def test_read_config_from_dict_none_instance():
    test_input = {"unknown_key": "some_value"}
    with pytest.raises(ValueError, match="Could not construct dataclass from dictionary"):
        read_config_from_dict(test_input)


def test_convert_forth_and_back():
    config_dict = convert_config_to_dict(config.configuration)
    read_config = read_config_from_dict(config_dict)
    assert config.configuration == read_config


def test_ignore_callable_and_dunder_methods():
    class Sample:
        def __init__(self):
            self.visible = "yes"
            self._hidden = "no"
            self.__private = "secret"

        def method(self):
            return "should be ignored"

    sample_obj = Sample()
    converted = convert_config_to_dict(sample_obj)

    assert "visible" in converted
    assert "_hidden" in converted
    assert "__private" not in converted
    assert "method" not in converted


def test_extract_parameter_list_from_config(expected_parameters):
    config.configuration.module_name = "dummy"
    config.configuration.project_path = "/tmp"  # noqa: S108
    config.configuration.seeding.seed = 12345

    parameter_list = extract_parameter_list_from_config(verbosity=False)

    assert "\n".join(parameter_list) == expected_parameters


def test_extract_parameter_list_from_config_preserve_verbosity():
    with patch("logging.getLogger") as mock_get_logger:
        mock_logger = mock_get_logger.return_value
        mock_logger.getEffectiveLevel.return_value = logging.DEBUG  # Simulate verbose logging
        parameter_list = extract_parameter_list_from_config()
        assert "-v" not in parameter_list


@pytest.mark.parametrize(
    "log_level, expected_v_flag",
    [
        (logging.INFO, "-v"),
        (logging.DEBUG, "-vv"),
    ],
)
def test_extract_parameter_list_from_config_preserve_verbosity_2(log_level, expected_v_flag):
    with patch("logging.getLogger") as mock_get_logger:
        mock_logger = mock_get_logger.return_value
        mock_logger.getEffectiveLevel.return_value = log_level

        parameter_list = extract_parameter_list_from_config()

        assert expected_v_flag in parameter_list
