# AGENTS.md

- Make sure to activate venv before running unit tests
- Other than unit tests, I don't think you are able to properly test the real application, forget about it

## Build, Lint, and Test Commands
- **Activate venv:** `source .venv/bin/activate`
- **Run all tests:** `make test` or `python -m unittest discover tests/ -v`
    - Activate the venv before running tests!
- **Run BasedPyright typecheck:** `basedpyright`

## Code Style Guidelines
- Target Python 3.10, especially using types like "list" instead of "List" (deprecated)
- Put imports at the top of the file, stop inlining imports in the middle of functions
- Use single quotes over double quotes
- Use relative imports (e.g., `from ..util.prompting import contextualize_news, contextualize_prompt`)
- Prefer type hints everywhere; see pyrightconfig.json for strictness (use BasedPyright for typechecking).
    - Class variables should have type hints, not only a lone self.var = 123 in __init__.
- Prefer explicit over implicit (avoid magic numbers, use constants).
- Use TODO/FIXME comments for future work.
- Do not remove my TODO/FIXME comments, or any comment at all, I can do it
- Tests use unittest with clear, descriptive method names.
