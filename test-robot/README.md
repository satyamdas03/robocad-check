# test-robot

A small robot repository the Action's self-test checks. It has known findings on purpose:

- `urdf/arm.urdf`: clean, with a mesh (`meshes/arm.stl`) found through `package.xml`.
- `urdf/caster.urdf`: a 5 g caster carrying an inertia far too large for its size (`inertia_too_large` fail). `--fix` writes a corrected copy.
- `urdf/pair.urdf` and `mjcf/pair.xml`: the same two-link arm in both formats; joint `j1`'s upper limit differs (1.5 vs 1.2), which `--compare` reports.
- `.robocad-baseline.json`: the findings above, so a run with `baseline:` passes and a new finding fails.
