# Agent guidance

- Use Conventional Commits.
- Give substantial components their own package under `src/pawnstorm`, with the public API re-exported from `__init__.py`.
- Prefer class-based component APIs when a component represents meaningful policy or state, but avoid classes for trivial stateless operations.
- Never use `if TYPE_CHECKING`; fix module boundaries and import cycles instead.
- Don't over unit test things, specially when most of the visible public behavior depends on configuration or input data.
- This is an educational project, whenever asked to work on something, make sure to optimize for understanding and always align with the user first
- In general, .md and .html files are for ephemeral planning/discussions, don't commit them unless explicitely asked.
