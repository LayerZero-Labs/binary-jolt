# Jolt's examples as guest programs

Jolt's own examples, built at the Jolt pin: the commit of the `third-party/jolt` git submodule (Jolt `44a878f0`, the
commit binary-jolt's Jolt compatibility follows). The corpus driver (`crates/binary-jolt/tests/corpus.rs`) proves all
of them by default; see the top-level README, "Building and running".

Each directory is one entry, one provable function of an example with the arguments its host passes:

| File | Contents |
|---|---|
| `program.elf` | the guest program, as Jolt's CLI builds it |
| `program.json` | the memory configuration of the function's `#[jolt::provable]` attributes |
| `fixture/input.bin`, `fixture/trusted_advice.bin`, `fixture/untrusted_advice.bin` | the SDK's serialization of the public, trusted and untrusted arguments |
| `fixture/advice_tape.bin` | the advice tape the SDK computes (only for guests with advice functions) |

`MANIFEST` lists the SHA-256 of every file and how they were built: the Jolt commit, the Rust toolchain, the ZeroOS
revision, the C compiler of ZeroOS's toolchain (for the guests with C code) and the command.

## Checking the corpus

```sh
tools/jolt-examples/generate.sh verify <build-dir>
```

The script initialises the submodule, builds Jolt's CLI and the examples inside it with Jolt's own toolchain (it
changes nothing there), and compares every output with `MANIFEST`. It fails if `MANIFEST` names another Jolt commit
than the submodule's. It needs Linux on x86-64, rustup, network access (the submodule, crates, and ZeroOS's musl
toolchain, which Jolt's CLI downloads) and a few GB in `<build-dir>`. The guests do not depend on the build
directory: two builds in different directories on two machines gave the same files.

## Exporting guests

`tools/jolt-examples/generate.sh export <build-dir> <out-dir> [entry filter]` writes guest directories to an external
destination. To use a separate checkout of the pinned Jolt revision, use
`tools/jolt-examples/dump.sh <jolt-checkout> <build-dir> <out-dir> [entry filter]`.

## Rebuilding at the same pin

```sh
tools/jolt-examples/generate.sh update <build-dir>
```

rewrites every entry and `MANIFEST`. A change in the dumper (`tools/jolt-examples/dumper`, which lists the entries and
their arguments) is the usual reason; review the diff before committing it.

## Moving the pin

1. Check out the new Jolt commit in the submodule and stage it:
   `git -C third-party/jolt fetch && git -C third-party/jolt checkout <commit> && git add third-party/jolt`.
2. Bring the dumper up to date with the new examples (entries, arguments, feature sets), then run
   `tools/jolt-examples/generate.sh update <build-dir>` and commit the submodule, the dumper and the corpus together.
3. The pin is also binary-jolt's Jolt compatibility target: the specification (`specs/binary-jolt`) and the
   compatibility layer (`crates/binary-jolt/src/jolt_eei`, `crates/binary-jolt/src/inlines`) cite `44a878f0`. Moving it means checking them against the
   new commit, then running the corpus driver on the new corpus.
