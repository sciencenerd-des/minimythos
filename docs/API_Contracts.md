# API Contracts — Mythos-Agent Interface Definitions

## 1. Core Interfaces

### 1.1 MythosModelWrapper

```python
class ReasoningResult:
    """Output of a single reasoning pass."""
    logits: torch.Tensor           # (B, T, vocab_size)
    head_outputs: dict[str, torch.Tensor]  # auxiliary head outputs
    loop_metrics: LoopMetrics      # recurrent loop diagnostics
    n_loops_executed: int          # actual loops (may differ from requested due to ACT)

class LoopMetrics:
    """Diagnostic metrics from the recurrent loop."""
    spectral_radius_max: float
    act_halt_distribution: list[float]  # per-position halt step
    mean_loops_used: float
    token_count: int

class MythosModelWrapper:
    """Wraps OpenMythos model for the Mythos-Agent platform."""

    def __init__(self, config: ModelConfig) -> None: ...
    def reason(self, input_ids: torch.Tensor, n_loops: int | None = None) -> ReasoningResult: ...
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int, n_loops: int = 8, **kwargs) -> torch.Tensor: ...
    def get_config(self) -> ModelConfig: ...
    def state_dict(self) -> dict: ...
    def load_state(self, path: str) -> None: ...
    def add_head(self, name: str, head: HeadBase) -> None: ...
```

### 1.2 HeadBase

```python
class HeadOutput:
    """Output from an auxiliary head."""
    name: str
    logits: torch.Tensor
    probs: torch.Tensor | None

class HeadBase(abc.ABC):
    """Abstract base for auxiliary prediction heads."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def forward(self, hidden_states: torch.Tensor) -> HeadOutput: ...

    @abstractmethod
    def loss(self, output: HeadOutput, targets: torch.Tensor) -> torch.Tensor: ...
```

### 1.3 ReasoningSession

```python
class ReasoningSession:
    """Manages a single reasoning lifecycle."""

    def __init__(self, model: MythosModelWrapper, config: ReasoningConfig) -> None: ...
    def prelude(self, input_ids: torch.Tensor) -> torch.Tensor: ...
    def run_loops(self, n_loops: int | None = None) -> ReasoningResult: ...
    def coda(self) -> ReasoningResult: ...
    def get_intermediate_states(self) -> list[torch.Tensor]: ...
```

## 2. Coding Agent Interfaces

### 2.1 RepoNavigator

```python
class RepoContext:
    """Structured repository context."""
    root_path: str
    file_tree: list[str]
    relevant_files: list[FileContent]
    language: str
    dependencies: list[str]

class FileContent:
    path: str
    content: str
    language: str
    line_count: int

class RepoNavigator:
    """Scans and navigates code repositories."""

    def scan(self, path: str, max_depth: int = 10) -> RepoContext: ...
    def get_file(self, repo_context: RepoContext, path: str) -> FileContent | None: ...
    def search(self, repo_context: RepoContext, query: str) -> list[FileContent]: ...
    def get_context_for_task(self, repo_context: RepoContext, task: Task) -> RepoContext: ...
```

### 2.2 Patcher

```python
class Patch:
    """A proposed code patch."""
    id: str
    file_path: str
    diff: str                      # unified diff format
    description: str
    confidence: float
    base_hash: str                 # git hash or content hash of original

class PatchResult:
    """Result of applying a patch."""
    success: bool
    applied_files: list[str]
    errors: list[str]

class Patcher:
    """Proposes and applies code patches."""

    def propose(self, context: RepoContext, plan: Plan, diagnostics: Diagnostics | None) -> Patch: ...
    def apply(self, repo_path: str, patch: Patch) -> PatchResult: ...
    def revert(self, repo_path: str, patch: Patch) -> PatchResult: ...
    def validate(self, patch: Patch) -> list[str]: ...
```

### 2.3 TestRunner

```python
class TestResult:
    """Result of running tests."""
    success: bool
    total: int
    passed: int
    failed: int
    errors: list[str]
    failures: list[TestFailure]
    runtime_seconds: float

class TestFailure:
    test_name: str
    error_message: str
    traceback: str
    file_path: str
    line_number: int

class LintResult:
    success: bool
    errors: list[LintError]
    warnings: list[LintWarning]

class TestRunner:
    """Executes tests, linters, and type checkers."""

    def run_tests(self, repo_path: str, test_filter: str | None = None) -> TestResult: ...
    def run_lint(self, repo_path: str) -> LintResult: ...
    def run_typecheck(self, repo_path: str) -> LintResult: ...
    def run_all(self, repo_path: str) -> dict[str, TestResult | LintResult]: ...
```

### 2.4 DiagnosticsParser

```python
class Diagnostics:
    """Parsed diagnostics from test/lint/typecheck output."""
    failure_type: FailureType
    errors: list[DiagnosticError]
    summary: str

class DiagnosticError:
    file_path: str
    line_number: int
    column: int
    message: str
    severity: str                  # error | warning | info
    source: str                    # test | lint | typecheck | runtime

class FailureType(str, Enum):
    syntax_or_compile_failure = "syntax_or_compile_failure"
    failing_test = "failing_test"
    wrong_world_model = "wrong_world_model"
    wrong_plan = "wrong_plan"
    tool_misuse = "tool_misuse"
    retrieval_failure = "retrieval_failure"
    repeated_no_progress = "repeated_no_progress"
    invalid_assumption = "invalid_assumption"
    unsafe_patch = "unsafe_patch"
    environment_mismatch = "environment_mismatch"

class DiagnosticsParser:
    """Parses and classifies errors from test/lint/typecheck output."""

    def parse_test_output(self, output: str, exit_code: int) -> Diagnostics: ...
    def parse_lint_output(self, output: str, exit_code: int) -> Diagnostics: ...
    def classify_failure(self, diagnostics: Diagnostics, attempt_history: list) -> FailureType: ...
```

### 2.5 RepairLoop

```python
class RepairResult:
    """Result of a full repair loop."""
    success: bool
    total_attempts: int
    final_patch: Patch | None
    reflections: list[Reflection]
    test_results: list[TestResult]
    stopped_reason: str            # success | max_retries | no_progress | unsafe
    total_runtime_seconds: float

class RepairLoop:
    """Orchestrates the full coding repair loop."""

    def __init__(self, config: RepairLoopConfig) -> None: ...
    def execute(self, task: Task, repo_context: RepoContext) -> RepairResult: ...
```

## 3. Memory Interfaces

### 3.1 Reflection

```python
class Reflection:
    """Structured reflection record."""
    reflection_id: str
    task_id: str
    attempt_id: str
    timestamp: str                 # ISO 8601
    context_hash: str              # hash of relevant context
    failure_type: FailureType
    expected: str
    observed: str
    root_cause_hypothesis: str
    invalidated_hypotheses: list[str]
    supported_hypotheses: list[str]
    repair_candidates: list[str]
    future_guardrail: str
    confidence: float              # 0.0 to 1.0
    evidence: list[str]
```

### 3.2 MemoryStore

```python
class MemoryQuery:
    """Query for memory retrieval."""
    failure_type: FailureType | None = None
    context_hash: str | None = None
    task_id: str | None = None
    text_query: str | None = None
    max_results: int = 10
    min_confidence: float = 0.0

class MemoryStore:
    """Unified memory storage and retrieval."""

    def store_reflection(self, reflection: Reflection) -> str: ...
    def store_trajectory(self, trajectory: Trajectory) -> str: ...
    def store_skill(self, skill: Skill) -> str: ...
    def query(self, query: MemoryQuery) -> list[Reflection | Trajectory | Skill]: ...
    def get_by_id(self, id: str) -> Reflection | Trajectory | Skill | None: ...
```

## 4. World Model Interfaces

### 4.1 WorldModel

```python
class Observation:
    """Structured environment observation."""
    state: dict
    metadata: dict
    timestamp: str

class Action:
    """An action taken by the agent."""
    type: str
    params: dict
    timestamp: str

class WorldPrediction:
    """Prediction from the world model."""
    predicted_state: dict | torch.Tensor
    uncertainty: float
    novelty: float
    reward_estimate: float | None

class WorldModel:
    """Predicts environment dynamics."""

    def predict(self, obs: Observation, action: Action, history: list) -> WorldPrediction: ...
    def rollout(self, initial_obs: Observation, actions: list[Action], steps: int) -> list[WorldPrediction]: ...
    def update(self, actual: Observation, predicted: WorldPrediction) -> float: ...
    def detect_mismatch(self, actual: Observation, predicted: WorldPrediction) -> bool: ...
```

## 5. Planner Interfaces

### 5.1 Planner

```python
class Plan:
    """A proposed action plan."""
    id: str
    actions: list[Action]
    expected_outcomes: list[WorldPrediction]
    confidence: float
    source: str                    # beam_search | mcts | policy | manual

class Planner:
    """Searches over action sequences."""

    def plan(self, context: RepoContext, task: Task, world_model: WorldModel | None) -> Plan: ...
    def replan(self, previous_plan: Plan, obstruction: str, context: RepoContext) -> Plan: ...
```

## 6. Learning Interfaces

### 6.1 ReplayBuffer

```python
class ReplaySample:
    """A sample from the replay buffer."""
    id: str
    data: dict
    priority: float
    timestamp: str
    tags: list[str]

class ReplayBuffer:
    """Prioritized replay buffer."""

    def add(self, sample: ReplaySample) -> None: ...
    def sample(self, n: int, strategy: str = "priority") -> list[ReplaySample]: ...
    def update_priority(self, id: str, priority: float) -> None: ...
    def size(self) -> int: ...
```

### 6.2 CheckpointRegistry

```python
class CheckpointEntry:
    """Registry entry for a model checkpoint."""
    id: str
    path: str
    created_at: str
    evaluation_scores: dict[str, float]
    status: str                    # candidate | promoted | rejected | rollback
    parent_id: str | None

class CheckpointRegistry:
    """Manages checkpoint lifecycle with evaluation gates."""

    def register(self, path: str, parent_id: str | None) -> str: ...
    def promote(self, id: str, eval_results: EvalResults) -> bool: ...
    def reject(self, id: str, reason: str) -> None: ...
    def get_promoted(self) -> CheckpointEntry | None: ...
    def get_candidates(self) -> list[CheckpointEntry]: ...
    def rollback(self, to_id: str) -> bool: ...
```

## 7. Environment Interfaces

### 7.1 EnvironmentAdapter

```python
class EnvStep:
    observation: Any
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]

class EnvironmentAdapter:
    @property
    def name(self) -> str: ...
    def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]: ...
    def step(self, action: Any) -> EnvStep: ...
    def action_space(self) -> Any: ...
    def observation_space(self) -> Any: ...
    def close(self) -> None: ...
```

### 7.2 EnvironmentRegistry

```python
class EnvironmentSpec:
    name: str
    family: str
    import_name: str | None
    local_first_score: int
    notes: str

class EnvironmentRegistry:
    def register(self, spec: EnvironmentSpec) -> None: ...
    def get(self, name: str) -> EnvironmentSpec: ...
    def list_all(self) -> list[EnvironmentSpec]: ...
    def list_available(self) -> list[EnvironmentSpec]: ...
    def create(self, name: str, **kwargs) -> EnvironmentAdapter: ...
```

## 8. Evaluation Interfaces

### 8.1 EvalRunner

```python
class EvalResults:
    """Results from an evaluation run."""
    run_id: str
    timestamp: str
    config_hash: str
    metrics: dict[str, float]
    task_results: list[TaskEvalResult]
    summary: str

class TaskEvalResult:
    task_id: str
    success: bool
    score: float
    attempts: int
    runtime_seconds: float
    details: dict

class EvalRunner:
    """Runs evaluation benchmarks."""

    def run(self, config: EvalConfig, model: MythosModelWrapper) -> EvalResults: ...
    def run_task(self, task_id: str, model: MythosModelWrapper) -> TaskEvalResult: ...
    def compare(self, results_a: EvalResults, results_b: EvalResults) -> dict: ...
```
