# Project Rules — Mythos-Agent Development Constraints

## 1. Code Quality Rules

1. All modules must be testable in isolation
2. All functions must have typed signatures where practical
3. All public interfaces must have docstrings
4. All configuration must be externalized to YAML or Pydantic models
5. No hardcoded paths, credentials, or magic numbers
6. All serialization must use Pydantic models for validation

## 2. Implementation Rules

1. Never leave placeholder architecture decisions undocumented
2. Never produce fake code, fake APIs, fake benchmarks, fake training results, or fake evaluation claims
3. Never silently skip hard parts — if blocked, say exactly what is blocked, implement surrounding infrastructure, leave explicit TODO
4. If a component cannot be fully implemented in one pass: create stub with explicit contracts, TODO markers, tests for the contract, and clear implementation path
5. Every training pipeline must emit structured artifacts (config, manifest, metrics, timestamps)
6. Every benchmark run must be reproducible
7. Every experimental claim must be backed by logs, metrics, or saved outputs

## 3. Testing Rules

1. Every module must have tests
2. Unit tests for pure logic
3. Integration tests for module interactions
4. End-to-end smoke tests for critical workflows
5. Regression tests for fixed bugs
6. Deterministic fixtures where possible
7. Contract tests for all interfaces

## 4. Documentation Rules

1. All docs must match the actual codebase — no drift
2. All API contracts must be documented before implementation
3. All schemas must be documented with examples
4. All configuration options must be documented with defaults and effects
5. All architectural decisions must be documented with rationale

## 5. Environment Rules

1. Local-first on MacBook Pro Apple Silicon
2. MLX / MLX-LM compatibility where practical
3. Prefer quantized inference and adapter-style training
4. No datacenter-scale compute assumption
5. Design for small-to-medium model experimentation

## 6. Dependency Rules

1. Minimize external dependencies
2. Prefer pure Python implementations where performance is not critical
3. PyTorch is the core ML framework
4. MLX is optional, activated by config
5. No dependency with GPL or AGPL license

## 7. Naming Conventions

1. Packages: `snake_case`
2. Classes: `PascalCase`
3. Functions: `snake_case`
4. Constants: `UPPER_SNAKE_CASE`
5. Config files: `snake_case.yaml`
6. Artifacts: `{type}_{timestamp}_{id}.json`
7. Test files: `test_{module_name}.py`

## 8. Git Rules

1. Never commit large binary files
2. Never commit secrets or credentials
3. Never commit generated files that can be reproduced
4. Commit messages must describe what and why

## 9. Configuration Rules

1. All configs must have sensible defaults
2. All configs must be serializable to YAML
3. All configs must be loadable from environment variables
4. Config precedence: CLI args > environment > config file > defaults
