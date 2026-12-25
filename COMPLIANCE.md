# API Compliance Declaration

This framework is a frontend routing wrapper over `ml-switcheroo-types` (`v0.0.2`), `ml-switcheroo-ir` (`v0.0.12`), `ml-switcheroo-compiler` (`v0.0.7`), `zero-jax` (`v0.12.2`), and `zero-chex` (`v0.1.92`), verified against `ml-ecosystem-snapshots` (`v0.0.11`, `optax_v0.2.9.json` + `catalogs/optax_ops.json` + `CANONICAL_OPTAX_OPS`) with zero local `.json` or non-CI `.yaml`/`.yml` files.
All mathematical and gradient computations evaluate through the central abstract IR with an internal Haskell-inspired algebraic typing spine (`src/zero_optax/_algebra/`).

- **100% Documentation Coverage**: Maintained across every file, module, class, method, function, and parameter (`src/`, `scripts/`, `tests/`).
- **100% Test Coverage**: Maintained across 100% of functions, lines, and branches (`src/zero_optax` and `scripts`).
- **Strong Typing (Haskell-Inspired)**: Explicit annotations everywhere; zero `Any`, `object`, `cast`, `getattr`/`setattr`/`hasattr`/`delattr`, reflection dunder tricks, `TYPE_CHECKING`, `# type: ignore`, `# pragma: no cover`, or `# noqa`; closed `ZeroOptaxDomainError` sum type + `Result`/`Validation` smart constructors + `FrontendDialectContract` law witnesses.
- **Minimal Acyclic Runtime Dependencies**: Only `ml-switcheroo-types` (`v0.0.2`), `ml-switcheroo-ir` (`v0.0.12`), `ml-switcheroo-compiler` (`v0.0.7`), `zero-jax` (`v0.12.2`), and `zero-chex` (`v0.1.92`) (`ml-switcheroo` omitted; `ml-ecosystem-snapshots` `v0.0.11` test-only; downstream `zero-flax`/`zero-orbax`/`zero-grain` decoupled via structural `Protocol`s).
