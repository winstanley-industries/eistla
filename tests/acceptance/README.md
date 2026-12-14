# External Public TLA+ Acceptance Suites (`//tests/acceptance`)

Orchestrates public, license-compatible TLA+ acceptance suites strictly via Bazel `http_archive` labels (`@tlaplus`, `@tlaplus_examples`, `@community_modules`) declared in `MODULE.bazel`. **Zero external `.tla`/`.cfg` files or source code are copied into this repository.**

## External Archives (`MODULE.bazel`)

| Bazel Repo | Upstream | Version / Commit | License |
|---|---|---|---|
| `@tlaplus` | `tlaplus/tlaplus` | `v1.7.4` | MIT |
| `@tlaplus_examples` | `tlaplus/Examples` | `b4f5c74b7cdd9cc7735ed9451858901d330b7815` | MIT / BSD-2-Clause / Apache-2.0 |
| `@community_modules` | `tlaplus/CommunityModules` | `cbf7a667423a3768aa3c87fe622faf7db1baa2e7` | MIT |

Note: `tlaplus/ValidationTestSuite` (Python/Jinja2/Git-LFS generator, 0 static `.cfg` files) and `tlaplus/model-checker-hardening` (Java 25/Maven + Apalache IR fuzzer, 0 static `.cfg` files) are not orchestrated via `http_archive` + `tlc_test` because they require runtime generators to materialize `.cfg` models.

## Package Layout & Macros

- `defs.bzl`:
  - `acceptance_tlc_test`: wraps `//tla:defs.bzl:tlc_test`, optionally emits AOT `tla_spec_binary` + `<name>_aot` (`with_aot = True` on verified codegen-clean specs), and optionally emits N-node loopback `acceptance_cluster_test` (`with_cluster = True`).
  - `acceptance_cli_test` + `acceptance_cli_runner.sh`: runs `eistla check` and `tlc2.TLC` without flag stripping for exit codes `75/76/77/150/151/255`, `-dfid`, `-continue`, `-view`, `-coverage`, `-dump`, `-maxSetSize`, `-config <spec>.tla`, and `tlc_compatible = False` specs.
  - `acceptance_cluster_test` + `acceptance_cluster_runner.sh`: spawns N loopback nodes and cross-checks single-node TLC when `tlc_compatible = True`.
- `tests/acceptance/BUILD.bazel`: harness smoke tests (HIR, AOT, Cluster, CLI).
- `tests/acceptance/tlaplus/suite/BUILD.bazel`: `tlaplus/tlaplus` `v1.7.4` `test-model/suite/` (103 active JUnit-backed specs).
- `tests/acceptance/tlaplus/BUILD.bazel`: `tlaplus/tlaplus` `v1.7.4` `test-model/` root + subdirectories (`AS`, `Bug279`, `CodePlexBug08`, `DoInitFunctor`, `EWD840/MC06`, `EvalOrder`, `Loop`, `ModuleOverwrites`, `PrintTraceRace`, `TSnapShot`, `coverage`, `simulation`, `symmetry`, `pcal`; `VoteProof/MC` tagged `manual`).
- `tests/acceptance/examples/BUILD.bazel`: `tlaplus/Examples` fast (`<=30s`) pure TLC v1.7.4 models (104 specs, plus 10 cluster targets and 104 AOT targets; 311 total AOT targets across `//tests/acceptance/...`) + 16 `CommunityModules` / `ALIAS` fast models (`tlc_compatible = False`).
- `tests/acceptance/community_modules/BUILD.bazel`: `tlaplus/CommunityModules` (4 `tlc_compatible = True` targets + 1 cluster target, and 20 `tlc_compatible = False` targets requiring `TLCExt` or Java overrides).

## Excluded / Manual / Caveated Specs

- **`@tlaplus` `suite/`**:
  - Excluded 12 non-JUnit/helper `.cfg`s: `test`, `test201a`, `test203a`, `test206a`, `test219a`, `test23bis`, `test30-true`, `test49a`, `test49b`, `test49c`, `testa`, `testfoo`.
  - Excluded `test61`: `@Ignore`d in upstream `Test61.java` (known TLC bug: `rc=151` on `ISpec` parameterized `INSTANCE`).
- **`@tlaplus` root & subdirs**:
  - Excluded multi-hour/infinite/Java-override/broken models: `Bug156/TE`, `EWD840/MC`, `Github432` (template `.cfg` placeholders mutated by Java test), `PlusCalOptions`, `UserModuleOverride*` (Java `.class`/`.jar` overrides), `checkpoint/InfiniteStateSpace`, `pcal/{DetlefTest,Detlefs,MacroQuicksort,MacroRealQuicksort,PcalPaxos,ULBakery}`, `simulation/BenchmarkSpec/MCInv`.
  - Tagged `manual`: `voteproof_mc` (multi-minute Paxos liveness spec with no JUnit driver).
  - `tlc_compatible = False`: `root_github798i`, `root_github798n` (`tla2tools.jar` v1.7.4 `Spec.java:92` appends `.cfg` to `-config <file>.tla`).
  - Upstream `@Ignore`d symmetry+liveness specs (`April20aMC`, `April20bMC`, `April21MC`, `April22MC`, `April25MC`, `April29MC`, `April29dMC`, `ChooseTableauSymmetryMC`, `LongMC`, `LongMCa`, `MC`, `MCa`, `May09MC`, `May09dMC`, `SymmetryLivenessTableauMC`, `TableauSymmetryMC`, `OneBitMutexMC`, `NQ/MC`, `NQ/MCa`): deterministically run under v1.7.4 (`rc=0` or `13`), flagged in comments for M3/Final review because an exact symmetry+liveness implementation may differ from TLC v1.7.4.
- **`@tlaplus_examples`**:
  - Excluded: `46` Apalache `symbolic` models, `3` `-generate` models, `31` `TLAPS`-dependent models (plus `bcastByz`, `braf/BufferedRandomAccessFile` missing `Common.tla`), and `42` slow (`>30s`) / `unknown`-runtime models.

## Running Acceptance Tests

```bash
# Reference TLC v1.7.4 validation (required 100% pass):
bazel test //tests/acceptance/... --//tla:engine=tlc --build_tests_only

# With CI lockfile & sandbox checks:
bazel test --config=ci --//tla:engine=tlc //tests/acceptance/... --build_tests_only

# Native Rust engine probe:
bazel test //tests/acceptance/... --//tla:engine=rust --build_tests_only --keep_going
```
