# Contributing Guidelines

Thank you for contributing to Smart API Payload Mutator!

## Getting Started

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Install development dependencies: `pip install -e ".[rl,dev]"`
4. Install pre-commit hooks: `pre-commit install`

## Development Workflow

1. Make your changes
2. Run tests: `pytest tests/ -v`
3. Run linting: `ruff check src/ tests/` and `ruff format src/ tests/`
4. Run type checking: `pyright src/`
5. Run training smoke tests: `pytest tests/ -m slow -v`
6. Commit with conventional commit messages
7. Push and open a Pull Request

## Code Style

- **Formatter**: Ruff (line length 100, double quotes, 4-space indent)
- **Linter**: Ruff (E, W, F, I, UP, B, C4, SIM)
- **Type Checker**: Pyright (basic mode)
- **Line Length**: 100 characters
- **Quote Style**: Double quotes

Run `ruff format src/ tests/` before committing.

## Commit Messages

Use conventional commits:

```
feat: add new mutation action
fix: fix audit log offset tracking
docs: update README with canonical evaluation
test: add smoke test for MaskablePPO
refactor: consolidate curriculum callbacks
```

## Testing

```powershell
# All tests
pytest tests/ -v

# Fast unit tests only
pytest tests/ -v -m "not slow and not integration and not local_lab"

# Training smoke tests (slow)
pytest tests/ -m slow -v

# Local lab integration tests (requires Docker)
pytest tests/ -m local_lab -v
```

## Pull Request Checklist

- [ ] Tests pass (`pytest tests/`)
- [ ] Linting passes (`ruff check src/ tests/`)
- [ ] Format check passes (`ruff format --check src/ tests/`)
- [ ] Type checking passes (`pyright src/`)
- [ ] Training smoke tests pass (`pytest tests/ -m slow`)
- [ ] Documentation updated if needed
- [ ] CHANGELOG.md updated with notable changes

## Reporting Bugs

Please include:
1. Clear description of the issue
2. Steps to reproduce
3. Expected vs actual behavior
3. Environment details (OS, Python version, dependencies)
4. Relevant logs or error messages

## Feature Requests

Open an issue with:
1. Clear problem statement
2. Proposed solution
3. Use cases and examples
4. Any relevant references or prior art

## Code of Conduct

Be respectful, inclusive, and constructive. Harassment, discrimination, and abusive behavior are not tolerated.