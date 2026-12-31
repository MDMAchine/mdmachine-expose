# EXPOSE Mac Universal validation (2026-12-16)

Source: commit 74656d2 (includes the CLAP state save/load fix). Built on an arm64 Mac, macOS 15.7, Xcode 15.2,
CMake 3.25.1, JUCE 8.0.12, deployment target 10.15, Release, `arm64;x86_64`.
Not signed, not zipped, not uploaded, not pushed. Recipe: `tools/mac_validate/`.

## Universal check (`lipo -info`, all 8 binaries)

`x86_64 arm64` for EXPOSE Send and EXPOSE Return in VST3, AU, CLAP and Standalone.

## Validators

| Format | Tool | Send | Return |
|---|---|---|---|
| VST3 | suite validator, strictness 10, GUI tests (25 test groups) | exit 0 | exit 0 |
| AU | auval -v aufx Exsd/Exrt Mdma | VALIDATION SUCCEEDED, exit 0 | VALIDATION SUCCEEDED, exit 0 |
| AU | suite validator, strictness 10 | exit 0 | exit 0 |
| CLAP | clap-validator 0.4.1 | 44 run, 29 passed, 1 warning, 13 skipped, 1 known tool crash | same |
| Standalone | launch, alive after 8 s | ALIVE | ALIVE |

The one CLAP failure is `param-conversions` crashing inside clap-validator (divide by zero at its
`params.rs:82`) because these plugins expose no parameters. It is a validator bug and is not counted as a pass.
The warning is the wrapper accepting random bytes on state load.

## Teeth (each check shown failing first)

- VST3 validator on a copy of the Send binary cut to 100 kB: exit 1, 2 of 2 tests failed.
- auval on a component code that does not exist (aufx Zzzz Mdma): exit 2, "didn't find the component".
- Standalone launch of a binary cut to 100 kB: exits at once, rc 126.
- CLAP state: with a locally patched clap-juce-extensions wrapper that rejects non-XML state, all 3
  state-reproducibility tests failed on each CLAP (`clap_plugin_state::load()` returned false). With the pristine
  pinned commit 55525c9 (0 modified files) they pass. That patched copy is why the first CLAP run failed; it was a
  wrong build input, not a plugin bug.

## Notes

- auval needs the AU registered, so both components were copied into the user Components folder for the run
  and removed afterwards (0 EXPOSE components left, LaunchAgents removed).
- Scratch lived in one build folder on the Mac and is left there for the next round.
