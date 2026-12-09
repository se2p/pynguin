#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides runtime variables for output."""

import enum


@enum.unique
class RuntimeVariable(str, enum.Enum):
    """Defines all runtime variables we want to store in the result CSV files.

    A runtime variable is either an output of the generation (e.g., obtained coverage)
    or something that can only be determined once the CUT is analysed (e.g., number of
    branches).

    It is perfectly fine to add new runtime variables in this enum, in any position, but
    it is essential to provide a unique name and a description for each new variable,
    because this description will become the text in the result.
    """

    # ========= Miscellaneous statistics =========

    # The module name for which we currently generate tests
    TargetModule = "TargetModule"

    # An identifier for this configuration for benchmarking
    ConfigurationId = "ConfigurationId"

    # An identifier of the cluster job
    RunId = "RunId"

    # An identifier for the project's name for benchmarking
    ProjectName = "ProjectName"

    # Total run time of Pynguin
    TotalTime = "TotalTime"

    # Time that Pynguin spent searching.
    SearchTime = "SearchTime"

    # Number of iterations of the test-generation algorithm
    AlgorithmIterations = "AlgorithmIterations"

    # The random seed used during the search.
    # A random one was used if none was specified in the beginning
    RandomSeed = "RandomSeed"

    # Code Objects in the SUT
    CodeObjects = "CodeObjects"

    # Predicates in the bytecode of the SUT
    Predicates = "Predicates"

    # Lines in the bytecode of the SUT
    Lines = "Lines"

    # Accessible objects under test (e.g., methods and functions)
    AccessibleObjectsUnderTest = "AccessibleObjectsUnderTest"

    # Number of all generatable types, i.e., the types we can generate values for
    GeneratableTypes = "GeneratableTypes"

    # Branch Coverage that is achieved by simply importing the SUT
    ImportBranchCoverage = "ImportBranchCoverage"

    # Line Coverage that is achieved by simply importing the SUT
    ImportLineCoverage = "ImportLineCoverage"

    # The number of goals, i.e., number of fitness functions
    Goals = "Goals"

    # The number of test cases pynguin is able to collect from an initial population if
    # initial population seeding is enabled
    CollectedTestCases = "CollectedTestCases"

    # The number of found test cases independent of it can be collected or not
    FoundTestCases = "FoundTestCases"

    # Indicates if a suitable test module was found to seed initial testcases
    SuitableTestModule = "SuitableTestModule"

    # The cyclomatic complexity as defined by McCabe based on elements of the SUT,
    # whose AST is accessible via the test cluster.
    McCabeAST = "McCabeAST"

    # The cyclomatic complexity as defined by McCabe based on the CFG of the
    # Code Objects in the SUT.
    McCabeCodeObject = "McCabeCodeObject"

    # The number of lines in the source file
    LineNos = "LineNos"

    # The number of created mutants
    NumberOfCreatedMutants = "NumberOfCreatedMutants"

    # The number of mutants actually checked (executed against the test suite).
    # May be smaller than NumberOfCreatedMutants when the mutation-analysis phase
    # is truncated by a time budget or a mutant-count cap.
    NumberOfCheckedMutants = "NumberOfCheckedMutants"

    # The number of killed mutants
    NumberOfKilledMutants = "NumberOfKilledMutants"

    # The number of mutants that caused a timeout
    NumberOfTimedOutMutants = "NumberOfTimedOutMutants"

    # The mutation score
    MutationScore = "MutationScore"

    # Store JSON serialized information about the signatures in the SUT, i.e.,
    # annotated and guessed parameter types as well as annotated and recorded
    # return types. Also store which types are base type matches of other types.
    SignatureInfos = "SignatureInfos"

    # Number of constructors
    NumberOfConstructors = "NumberOfConstructors"

    # ========= Values collected during analyses =========

    # Time spent sending LLM requests for type inference
    TypeInferenceLLMTime = "TypeInferenceLLMTime"

    # Number of LLM requests for type inference
    TypeInferenceLLMCalls = "TypeInferenceLLMCalls"

    # Number of failed parameter LLM type inferences
    TypeInferenceFailedParameters = "TypeInferenceFailedParameters"

    # Number of parameters for which a type could be inferred
    TypeInferenceInferredParameters = "TypeInferenceInferredParameters"

    # Json representation for the inferred signature´s
    LLMInferredSignatures = "LLMInferredSignatures"

    # ========= Values collected during search =========

    # Obtained coverage (of the chosen testing criterion(s)) at different points in time
    CoverageTimeline = "CoverageTimeline"

    # Obtained line coverage at different points in time, whatever criteria the search
    # optimises; requesting it makes the search trace lines as well
    LineCoverageTimeline = "LineCoverageTimeline"

    # Obtained size values at different points in time
    SizeTimeline = "SizeTimeline"

    # Obtained length values at different points in time
    LengthTimeline = "LengthTimeline"

    # Obtained fitness values at different points in time
    FitnessTimeline = "FitnessTimeline"

    # Total number of exceptions
    TotalExceptionsTimeline = "TotalExceptionsTimeline"

    # Number of species in the population (speciation)
    SpeciesCountTimeline = "SpeciesCountTimeline"

    # Share of the population taken by the largest species (speciation)
    LargestSpeciesShareTimeline = "LargestSpeciesShareTimeline"

    # Individuals kept only by min-survivors or newborn protection (speciation)
    ProtectedIndividualsTimeline = "ProtectedIndividualsTimeline"

    # Newborn species protected in the population (speciation)
    ProtectedSpeciesTimeline = "ProtectedSpeciesTimeline"

    # Total number of species founded during the search (speciation)
    SpeciesFounded = "SpeciesFounded"

    # Number of executed test cases
    Executed = "Executed"

    # Number of additional test case executions caused by type tracing
    TypeTracingExecutions = "TypeTracingExecutions"

    # Time overhead (ns) caused by type tracing executions
    TypeTracingTime = "TypeTracingTime"

    # ========= Values collected at the end of the search =========

    # Total number of statements in the resulting test suite
    Length = "Length"

    # Number of tests in the resulting test suite
    Size = "Size"

    # Fitness value of the best individual
    Fitness = "Fitness"

    # Obtained mean coverage of the chosen testing criterion(s)
    Coverage = "Coverage"

    # Obtained branch coverage
    BranchCoverage = "BranchCoverage"

    # Obtained line coverage
    LineCoverage = "LineCoverage"

    # Obtained checked coverage with no assertions.
    # Requires CHECKED coverage to be enabled.
    StatementCheckedCoverage = "StatementCheckedCoverage"

    # ========= Values collected after post-processing and re-execution =========
    # These values might differ from the above values, if tests are flaky and thus
    # produce a different execution trace or the test have been modified
    # during post-processing.

    # Obtained checked coverage with assertions.
    # Requires CHECKED coverage to be enabled.
    AssertionCheckedCoverage = "AssertionCheckedCoverage"

    # Total number of statements in the resulting test suite
    FinalLength = "FinalLength"

    # Number of tests in the resulting test suite
    FinalSize = "FinalSize"

    # Obtained branch coverage
    FinalBranchCoverage = "FinalBranchCoverage"

    # Obtained line coverage
    FinalLineCoverage = "FinalLineCoverage"

    # The number of assertions in the generated test suite
    Assertions = "Assertions"

    # The number of generated assertions that were removed, since
    # they do not increase the resulting checked coverage.
    # Only populated when using CHECKED_MINIMIZING.
    DeletedAssertions = "DeletedAssertions"

    # Which LLM strategy is applied. This is mainly
    # for final result grouping
    LLMStrategy = "LLMStrategy"

    # ========= LLM refinement (test post-processing) =========

    # Number of tests that were considered by the refinement step.
    TestsProcessed = "TestsProcessed"

    # Number of tests that were successfully refined.
    TestsRefined = "TestsRefined"

    # Total number of repair iterations performed across all processed tests.
    RepairIterations = "RepairIterations"

    # Number of tests where refinement failed (original test kept).
    FailedRefinements = "FailedRefinements"

    # Whether the refined suite covered less than the exported one and was discarded.
    RefinementCoverageGuardReverted = "RefinementCoverageGuardReverted"

    # Average readability score of original tests (aggregate).
    ReadabilityScoreOriginal = "ReadabilityScoreOriginal"

    # Average readability score of refined tests (aggregate).
    ReadabilityScoreRefined = "ReadabilityScoreRefined"

    # ReadabilityScoreRefined - ReadabilityScoreOriginal.
    ReadabilityDelta = "ReadabilityDelta"

    # Refinement cost metrics (aggregated per module/run)
    RefinementLLMCalls = "RefinementLLMCalls"
    RefinementLLMInputTokens = "RefinementLLMInputTokens"
    RefinementLLMOutputTokens = "RefinementLLMOutputTokens"
    RefinementWallTimeSeconds = "RefinementWallTimeSeconds"

    # Refinement mutation-filtering metrics (aggregated per module/run)
    RefinementAssertionsInferred = "RefinementAssertionsInferred"
    RefinementAssertionsRemoved = "RefinementAssertionsRemoved"
    RefinementAssertionsKept = "RefinementAssertionsKept"
    RefinementMutantsGenerated = "RefinementMutantsGenerated"
    RefinementMutantsKilledTotal = "RefinementMutantsKilledTotal"
    RefinementSuiteBaselineSize = "RefinementSuiteBaselineSize"
    RefinementPerTestContributionMean = "RefinementPerTestContributionMean"
    RefinementSuiteContributionMean = "RefinementSuiteContributionMean"

    # Pre- and post-refinement mutation metrics
    PreRefinementMutationScore = "PreRefinementMutationScore"
    PreRefinementKilledMutants = "PreRefinementKilledMutants"
    PreRefinementCheckedMutants = "PreRefinementCheckedMutants"
    PreRefinementTimedOutMutants = "PreRefinementTimedOutMutants"
    PostRefinementMutationScore = "PostRefinementMutationScore"
    PostRefinementKilledMutants = "PostRefinementKilledMutants"
    PostRefinementCheckedMutants = "PostRefinementCheckedMutants"
    PostRefinementTimedOutMutants = "PostRefinementTimedOutMutants"

    # Per-phase coverage metrics
    PostSearchCoverage = "PostSearchCoverage"
    PostAssertionGenerationCoverage = "PostAssertionGenerationCoverage"
    PreRefinementCoverage = "PreRefinementCoverage"
    PostRefinementCoverage = "PostRefinementCoverage"

    # Per-phase assertions metrics
    PostSearchAssertions = "PostSearchAssertions"
    PostAssertionGenerationAssertions = "PostAssertionGenerationAssertions"
    PreRefinementAssertions = "PreRefinementAssertions"
    PostRefinementAssertions = "PostRefinementAssertions"

    # Per-phase mutation metrics
    PostAssertionGenerationMutationScore = "PostAssertionGenerationMutationScore"
    PostAssertionGenerationKilledMutants = "PostAssertionGenerationKilledMutants"
    PostAssertionGenerationCheckedMutants = "PostAssertionGenerationCheckedMutants"
    PostAssertionGenerationTimedOutMutants = "PostAssertionGenerationTimedOutMutants"

    # Number of total LLM calls
    TotalLLMCalls = "TotalLLMCalls"

    # Problem card counters per card type: for each enabled type, the cards
    # extracted, selected and published, and the test cases admitted, surviving and
    # the goals they cover, joined by slashes
    LLMProblemCardStats = "LLMProblemCardStats"

    # Seconds the synchronous search loop spent blocked waiting for LLM responses
    LLMBlockingTimeSeconds = "LLMBlockingTimeSeconds"

    # Seconds from the start of the search to the end of its loop, without the shutdown
    # of the LLM queries (unlike SearchTime)
    LLMActiveSearchSeconds = "LLMActiveSearchSeconds"

    # Seconds between the end of the search loop and the end of the LLM query shutdown
    LLMShutdownSeconds = "LLMShutdownSeconds"

    # Whether an LLM query sequence was still running when the search loop ended
    LLMSequencePendingAtSearchEnd = "LLMSequencePendingAtSearchEnd"

    # Whether an LLM query sequence was not delivered to the search when its loop ended
    LLMSequenceUnreadAtSearchEnd = "LLMSequenceUnreadAtSearchEnd"

    # Times the stall length was doubled
    LLMBackOffs = "LLMBackOffs"

    # LLM query sequences (a stall's queries, a producer query or the initial query)
    # handed to the query strategy
    LLMSequencesDispatched = "LLMSequencesDispatched"

    # LLM query sequences whose result the search received
    LLMSequencesDelivered = "LLMSequencesDelivered"

    # Seconds in which an LLM query sequence was running, on any thread
    LLMPendingSeconds = "LLMPendingSeconds"

    # Generations that started and ended while the same LLM query sequence was running
    LLMPendingGenerations = "LLMPendingGenerations"

    # Seconds spent in those generations
    LLMPendingGenerationSeconds = "LLMPendingGenerationSeconds"

    # LLM queries whose result returned after the search had ended and was discarded
    LLMQueriesCancelled = "LLMQueriesCancelled"

    # Seconds from the end of each delivered sequence to its delivery, summed
    LLMSequenceToIntegrationSeconds = "LLMSequenceToIntegrationSeconds"

    # Number of input tokens sent LLM to model
    TotalLLMInputTokens = "TotalLLMInputTokens"

    # Number of input tokens sent LLM to model
    TotalLLMOutputTokens = "TotalLLMOutputTokens"

    # Number of LLM responses with no python code within them
    TotalCodelessLLMResponses = "TotalCodelessLLMResponses"

    # Number of logical LLM queries issued (cache hits and endpoint requests alike)
    TotalLLMLogicalQueries = "TotalLLMLogicalQueries"

    # Number of actual LLM endpoint requests made (retries count separately per attempt)
    TotalLLMEndpointRequests = "TotalLLMEndpointRequests"

    # Number of logical LLM queries served from the response cache
    TotalLLMCacheHits = "TotalLLMCacheHits"

    # Number of seconds LLM queries took
    LLMQueryTime = "LLMQueryTime"

    # Mean size, in characters, of the module context in the prompts of the logical
    # LLM calls made through the LLM agent (calls without module context excluded)
    LLMContextChars = "LLMContextChars"

    # Logical LLM calls that returned a response from the endpoint (cache hits excluded)
    LLMCallsSucceeded = "LLMCallsSucceeded"

    # Logical LLM calls that failed without a response for a reason other than a timeout
    LLMCallsFailed = "LLMCallsFailed"

    # Logical LLM calls that failed because the request timed out
    LLMCallsTimedOut = "LLMCallsTimedOut"

    # Share of LLM statements admitted to a test case, over all responses parsed during
    # the search (admitted / (admitted + dropped))
    LLMParsedStatementRatio = "LLMParsedStatementRatio"

    # Wall-clock seconds spent on LLM work before the first search iteration
    # (initial population seeding and the initial uncovered-targets query)
    LLMPreSearchTime = "LLMPreSearchTime"

    # Number of query rounds of the LLM algorithm (the LLM-only baseline), the
    # initial query included
    LLMOnlyIterations = "LLMOnlyIterations"

    # Number of stall-triggered LLM queries that were sent
    LLMStallQueriesSubmitted = "LLMStallQueriesSubmitted"

    # Number of stall-triggered LLM queries that returned a response
    LLMStallResponsesReceived = "LLMStallResponsesReceived"

    # Number of test cases from stall-triggered LLM queries added to the population
    LLMStallTestsPublished = "LLMStallTestsPublished"

    # Number of detected stalls without an LLM query because too little budget remained
    LLMStallSkippedBudget = "LLMStallSkippedBudget"

    # Number of detected stalls without an LLM query because a stall or initial query
    # was still in flight; a stall behind a producer query only waits for its slot
    LLMStallSkippedInFlight = "LLMStallSkippedInFlight"

    # Number of test cases from background LLM queries dropped on arrival, because
    # the search had covered every goal the query aimed at in the meantime and the
    # test cases cover no goal that is still uncovered
    LLMAsyncStaleResults = "LLMAsyncStaleResults"

    # Number of LLM queries sent by the continuous producer
    LLMProducerQueriesSubmitted = "LLMProducerQueriesSubmitted"

    # Number of test cases from continuous-producer LLM queries added to the population
    LLMProducerTestsPublished = "LLMProducerTestsPublished"

    # Number of repair calls sent for failing test cases of continuous-producer answers
    LLMProducerRepairCalls = "LLMProducerRepairCalls"

    # Number of test cases of continuous-producer answers that raised or timed out when
    # first executed, before any repair
    LLMProducerTestsFailing = "LLMProducerTestsFailing"

    # Number of repaired test cases of continuous-producer answers that ran cleanly
    # and were added to the population
    LLMProducerTestsRepaired = "LLMProducerTestsRepaired"

    # Number of repair calls sent for failing test cases of stall answers
    LLMStallRepairCalls = "LLMStallRepairCalls"

    # Number of test cases of stall answers that raised or timed out when first
    # executed, before any repair
    LLMStallTestsFailing = "LLMStallTestsFailing"

    # Number of repaired test cases of stall answers that ran cleanly and were added
    # to the population
    LLMStallTestsRepaired = "LLMStallTestsRepaired"

    # Number of times a target callable was backed off because the LLM answers for it
    # kept failing (``llm_target_failure_limit``)
    LLMTargetsBackedOffFailing = "LLMTargetsBackedOffFailing"

    # Number of LLM calls asking the LLM to repair one of its responses during the search
    LLMRepairCalls = "LLMRepairCalls"

    # Total of LLM test cases tha are merged into the population
    TotalLTCs = "TotalLTCs"

    # LLM test cases injected into the population during the search
    LLMInjectedTests = "LLMInjectedTests"

    # Injected LLM test cases with a lineage member in the population after the first
    # selection following their injection
    LLMInjectedAdmitted = "LLMInjectedAdmitted"

    # Injected LLM test cases with a lineage member in the final population
    LLMInjectedSurvived = "LLMInjectedSurvived"

    # Offspring blended from injected LLM test cases, per channel
    LLMBlendGoalCrossoverBred = "LLMBlendGoalCrossoverBred"
    LLMBlendMutantBred = "LLMBlendMutantBred"
    LLMBlendTournamentCrossoverBred = "LLMBlendTournamentCrossoverBred"

    # Blended offspring that made it into the population after their first selection
    LLMBlendGoalCrossoverAdmitted = "LLMBlendGoalCrossoverAdmitted"
    LLMBlendMutantAdmitted = "LLMBlendMutantAdmitted"
    LLMBlendTournamentCrossoverAdmitted = "LLMBlendTournamentCrossoverAdmitted"

    # Blended offspring with a descendant in the final population
    LLMBlendGoalCrossoverSurvived = "LLMBlendGoalCrossoverSurvived"
    LLMBlendMutantSurvived = "LLMBlendMutantSurvived"
    LLMBlendTournamentCrossoverSurvived = "LLMBlendTournamentCrossoverSurvived"

    # Lineage members put back into the population by lineage elitism
    LLMLineageElitismReinsertions = "LLMLineageElitismReinsertions"

    # Statements of the final population that stem from an LLM response (an LLM test
    # case or a pooled LLM construction sequence), kept through cloning, mutation and
    # crossover
    LLMDerivedStatements = "LLMDerivedStatements"

    # Share of the final population's statements that stem from an LLM response
    LLMDerivedStatementShare = "LLMDerivedStatementShare"

    # Statements of the final test suite (the archive, or the best individuals if the
    # archive is empty) before post-processing that stem from an LLM response
    LLMDerivedSuiteStatements = "LLMDerivedSuiteStatements"

    # Share of the final test suite's statements that stem from an LLM response
    LLMDerivedSuiteStatementShare = "LLMDerivedSuiteStatementShare"

    # Number of LLM-suggested constants added to the constant pool
    LLMConstantsAdded = "LLMConstantsAdded"

    # Number of LLM construction sequences added to the object pool
    LLMObjectPoolSequencesAdded = "LLMObjectPoolSequencesAdded"

    # Number of times the test factory reused a pooled LLM construction sequence
    LLMObjectPoolSequencesUsed = "LLMObjectPoolSequencesUsed"

    # LLM statements admitted to a test case and resolved against the cluster
    LLMAdmitted = "LLMAdmitted"

    # LLM statements admitted as raw CST whose call could not be resolved
    LLMAdmittedUnresolvedCall = "LLMAdmittedUnresolvedCall"

    # Non-SUT imports from LLM output kept as raw statements
    LLMAdmittedImport = "LLMAdmittedImport"

    # Compound blocks (for/with/if/try/while) from LLM output kept whole
    LLMAdmittedCompound = "LLMAdmittedCompound"

    # LLM statements dropped because they reference a name that is not in scope
    LLMDroppedUnknownNames = "LLMDroppedUnknownNames"

    # LLM statements dropped because their shape is unsupported
    LLMDroppedUnsupportedShape = "LLMDroppedUnsupportedShape"

    # LLM asserts lifted into Assertion objects
    LLMAssertionLifted = "LLMAssertionLifted"

    # LLM asserts of an unsupported shape kept as raw statements
    LLMAssertionKeptRaw = "LLMAssertionKeptRaw"

    # LLM asserts dropped because they reference a name that is not in scope
    LLMAssertionDropped = "LLMAssertionDropped"

    # Names in LLM ``from m import name`` statements re-targeted to the module under test
    LLMImportNamesRepaired = "LLMImportNamesRepaired"

    # Names in LLM ``from m import name`` statements dropped because they do not exist
    LLMImportNamesDropped = "LLMImportNamesDropped"

    # The coverage before LLM call for uncovered targets (initial coverage)
    CoverageBeforeLLMCall = "CoverageBeforeLLMCall"

    # The coverage after LLM call for uncovered targets
    CoverageAfterLLMCall = "CoverageAfterLLMCall"

    # Total assertions added to test cases that were received from the LLM
    TotalAssertionsAddedFromLLM = "TotalAssertionsAddedFromLLM"

    # Total assertions added to test cases
    TotalAssertionsReceivedFromLLM = "TotalAssertionsReceivedFromLLM"

    # Discovered non-whitelisted C-extension modules in the SUT
    CExtensionModules = "CExtensionModules"

    # Whether the subprocess mode was used or not
    SubprocessMode = "SubprocessMode"

    # Number of unique generated crash revealing tests
    CrashRevealingSize = "CrashRevealingSize"

    # Total number of statements searched with local search
    LocalSearchTotalStatements = "LocalSearchTotalStatements"

    # Total number of statements searched with local search that were successful (i.e., improved
    # fitness)
    LocalSearchNumberOfSuccessfulStatements = "LocalSearchNumberOfSuccessfulStatements"

    # Total number of mutations made with local search of all statements mutated.
    LocalSearchTotalMutations = "LocalSearchTotalMutations"

    # Total number of LLM local search calls
    TotalLocalSearchLLMCalls = "TotalLocalSearchLLMCalls"

    # Total number of LLM local search calls which were successful
    TotalLocalSearchLLMSuccessCalls = "TotalLocalSearchLLMSuccessCalls"

    # Total number of LLM local search calls which were made despite failing test cases
    TotalLocalSearchLLMCallsFailingTests = "TotalLocalSearchLLMCallsFailingTests"

    # Total number of LLM local search calls which were successful despite failing test cases
    TotalLocalSearchLLMSuccessCallsDespiteFailing = "TotalLocalSearchLLMSuccessCallsDespiteFailing"

    # Total number of LLM local search calls which were skipped due to no relevant code or all
    # branches covered
    TotalLocalSearchSkippedLLMCalls = "TotalLocalSearchSkippedLLMCalls"

    # Total time spent in local search
    TotalLocalSearchTime = "TotalLocalSearchTime"

    # Total time spent in local search fitness evaluation
    TotalLocalSearchFitnessEvaluationTime = "TotalLocalSearchFitnessEvaluationTime"

    # Total local search iterations
    TotalLocalSearchIterations = "TotalLocalSearchIterations"

    # Total number of exploratory moves that were not successful
    LocalSearchUnsuccessfulExploratoryMoves = "LocalSearchUnsuccessfullyExploratoryMoves"

    # Total number of exploratory moves that were successful (i.e., changed fitness)
    LocalSearchSuccessfulExploratoryMoves = "LocalSearchSuccessfulExploratoryMoves"

    # ========= LLM mock generation =========

    # Total number of classes classified as mock targets for the module under test
    MockTargetsTotal = "MockTargetsTotal"

    # Number of mock targets decided by heuristic base rules (no LLM needed)
    MockTargetsFromRules = "MockTargetsFromRules"

    # Number of mock targets decided by the LLM via proxy-cache classification
    MockTargetsFromLLM = "MockTargetsFromLLM"

    # Number of mock targets for which return-value hints were produced
    MockHintTargets = "MockHintTargets"

    # Number of untyped parameters bound directly to a boundary mock (no type tracing)
    MockUntypedParams = "MockUntypedParams"

    # Wall-clock seconds spent in the mock-generation pipeline (classify + hints)
    MockGenerationTime = "MockGenerationTime"

    # Number of MockStatements present in the final generated test suite
    MockStatementsInserted = "MockStatementsInserted"

    # ========= Centralized asynchronous LLM query worker =========

    # Number of LLM queries issued by the async worker
    TotalLLMWorkerQueries = "TotalLLMWorkerQueries"

    # Number of logical LLM queries of the async worker (cache hits and endpoint
    # requests alike)
    TotalLLMWorkerLogicalQueries = "TotalLLMWorkerLogicalQueries"

    # Number of LLM endpoint requests of the async worker (each retry counts)
    TotalLLMWorkerEndpointRequests = "TotalLLMWorkerEndpointRequests"

    # Number of logical LLM queries of the async worker served from the response cache
    TotalLLMWorkerCacheHits = "TotalLLMWorkerCacheHits"

    # Number of targets the async worker dropped without a query because no callable of
    # the test cluster starts at their first line, e.g. a protected method, a nested
    # function, or module-level code
    TotalLLMWorkerTargetsWithoutCallable = "TotalLLMWorkerTargetsWithoutCallable"

    # Total wall-clock seconds spent on async worker LLM queries
    TotalLLMWorkerQueryTimeSeconds = "TotalLLMWorkerQueryTimeSeconds"

    # Number of input tokens sent by the async worker
    TotalLLMWorkerInputTokens = "TotalLLMWorkerInputTokens"

    # Number of output tokens received by the async worker
    TotalLLMWorkerOutputTokens = "TotalLLMWorkerOutputTokens"

    # Estimated USD cost of the async worker's queries
    EstimatedLLMWorkerCostUSD = "EstimatedLLMWorkerCostUSD"

    # ========= Island model =========

    # Number of islands whose results were merged into the final test suite
    IslandsMerged = "IslandsMerged"

    # Number of test cases returned by all islands before deduplication
    IslandTestCasesBeforeDedup = "IslandTestCasesBeforeDedup"

    # Number of test cases left after deduplication across islands
    IslandTestCasesAfterDedup = "IslandTestCasesAfterDedup"

    # Number of duplicate test cases removed when merging the island results
    IslandDuplicateTestCasesRemoved = "IslandDuplicateTestCasesRemoved"

    # Number of migrants sent by all islands because a new goal was covered
    MigrantsSentGoalTriggered = "MigrantsSentGoalTriggered"

    # Number of migrants sent by all islands at periodic migration events
    MigrantsSentPeriodic = "MigrantsSentPeriodic"

    # Number of received migrants accepted into an island population, duplicates excluded
    MigrantsReceived = "MigrantsReceived"

    # Number of migrants skipped as duplicates, either before sending or on arrival
    MigrantsDroppedAsDuplicate = "MigrantsDroppedAsDuplicate"

    # ========= LOGOS Evaluation Metrics =========
    LogosCacheHits = "LogosCacheHits"
    LogosCacheMisses = "LogosCacheMisses"

    LogosTemplatesGenerated = "LogosTemplatesGenerated"
    LogosFirstTrySuccesses = "LogosFirstTrySuccesses"

    LogosRepairLoop1 = "LogosRepairLoop1"
    LogosRepairLoop2 = "LogosRepairLoop2"
    LogosRepairLoop3 = "LogosRepairLoop3"
    LogosRepairLoopFailed = "LogosRepairLoopFailed"
    LogosTotalCombinedTestCases = "LogosTotalCombinedTestCases"
    LogosIntegrationSuccesses = "LogosIntegrationSuccesses"
    LogosIntegrationFailures = "LogosIntegrationFailures"
    LogosIntegrationTargetExceptions = "LogosIntegrationTargetExceptions"

    # Number of coverage plateaus on which LOGOS generated seeds for uncovered callables
    LogosPlateauInterventions = "LogosPlateauInterventions"

    # Number of seeds LOGOS injected on coverage plateaus
    LogosPlateauSeeds = "LogosPlateauSeeds"

    # Number of cached LOGOS seeds re-inserted, mutated, during breeding
    LogosReinsertedSeeds = "LogosReinsertedSeeds"

    # Number of callables LLDynaMOSA escalated to LOGOS after a stall query that
    # covered no new goal
    LogosEscalations = "LogosEscalations"

    # Number of LOGOS seeds the escalations injected into the population
    LogosEscalationSeeds = "LogosEscalationSeeds"

    def __repr__(self):
        return f"{self.name}"
