"""Vendor the Plonky3 crates magnetar's binary-WHIR backend needs.

Copies, from a Plonky3 checkout at 0d803737b681774186cd283b1fd2d8e493655c82 with `local.diff` and `local-prover.diff`
applied, every crate in the dependency closure of the crates `magnetar`'s feature `pcs-whir` uses, into this
directory: `src/`, `build.rs` and `README.md` (the crates' docs include it) only (no benches, examples or integration
tests). Each manifest is rewritten to stand alone: the workspace-inherited package fields and dependency specs are
resolved from the Plonky3 workspace, Plonky3 crates become path dependencies on their vendored copies,
dev-dependencies, bench/example/test targets and workspace lints are dropped, `publish = false` is set, and a
modification notice line heads each manifest. Nothing else changes.

usage: python3 -I vendor.py PLONKY3_CHECKOUT OUT_DIR
"""
import os
import shutil
import sys
import tomllib

ROOTS = ["p3-binary-dft", "p3-binary-field", "p3-binary-pcs", "p3-challenger", "p3-commit", "p3-field", "p3-keccak",
         "p3-maybe-rayon", "p3-merkle-tree", "p3-multilinear-util", "p3-sumcheck", "p3-symmetric", "p3-util", "p3-whir"]
PACKAGE_KEYS = ["name", "description", "version", "edition", "license", "repository", "homepage", "keywords",
                "categories", "rust-version", "build", "links"]


def toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {toml_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(v)


def resolve_dep(name, spec, ws_deps, dirs, here):
    if isinstance(spec, str):
        spec = {"version": spec}
    spec = dict(spec)
    if spec.pop("workspace", False):
        base = ws_deps[name]
        base = {"version": base} if isinstance(base, str) else dict(base)
        extra = spec.pop("features", [])
        merged = dict(base)
        merged.update(spec)
        if extra:
            merged["features"] = list(dict.fromkeys(base.get("features", []) + extra))
        spec = merged
    real = spec.get("package", name)
    if real in dirs:
        spec.pop("version", None)
        spec.pop("git", None)
        spec["path"] = os.path.relpath(dirs[real], here)
    return spec


def manifest(path, ws, dirs, here):
    t = tomllib.load(open(path, "rb"))
    wpkg, wdeps = ws["workspace"]["package"], ws["workspace"]["dependencies"]
    out = ["# Modified by LayerZero Labs in 2026 (from Plonky3); see third-party/plonky3-0d803737/MODIFICATIONS.md.",
           "# Vendored from Plonky3 @ 0d803737 by vendor.py: workspace fields resolved, path dependencies,",
           "# no dev-dependencies, benches, examples or tests. See ../README.md.", "[package]"]
    pkg = t["package"]
    for k in PACKAGE_KEYS:
        if k in pkg:
            v = pkg[k]
            if isinstance(v, dict) and v.get("workspace"):
                v = wpkg[k]
            out.append(f"{k} = {toml_value(v)}")
    out.append("publish = false")
    out.append("autobenches = false\nautoexamples = false\nautotests = false")
    if "lib" in t:
        out.append("\n[lib]")
        for k, v in t["lib"].items():
            out.append(f"{k} = {toml_value(v)}")
    if "features" in t:
        out.append("\n[features]")
        for k, v in t["features"].items():
            out.append(f"{toml_value(k)} = {toml_value(v)}")
    for sec in ("dependencies", "build-dependencies"):
        if sec in t:
            out.append(f"\n[{sec}]")
            for name, spec in t[sec].items():
                out.append(f"{name} = {toml_value(resolve_dep(name, spec, wdeps, dirs, here))}")
    for target, tables in t.get("target", {}).items():
        for sec in ("dependencies", "build-dependencies"):
            if sec in tables:
                out.append(f"\n[target.{toml_value(target)}.{sec}]")
                for name, spec in tables[sec].items():
                    out.append(f"{name} = {toml_value(resolve_dep(name, spec, wdeps, dirs, here))}")
    return "\n".join(out) + "\n"


def main(src, dst):
    # The crate directories under dst are deleted before they are copied: dst must not overlap the checkout.
    s, d = os.path.realpath(src), os.path.realpath(dst)
    if os.path.commonpath([s, d]) in (s, d):
        sys.exit(f"vendor.py: the output {d} overlaps the Plonky3 checkout {s}")
    ws = tomllib.load(open(os.path.join(src, "Cargo.toml"), "rb"))
    pkgdir = {}
    for m in ws["workspace"]["members"]:
        p = os.path.join(src, m, "Cargo.toml")
        if os.path.exists(p):
            pkgdir[tomllib.load(open(p, "rb"))["package"]["name"]] = m

    def deps(name):
        t = tomllib.load(open(os.path.join(src, pkgdir[name], "Cargo.toml"), "rb"))
        tables = [t.get("dependencies", {}), t.get("build-dependencies", {})]
        tables += [x.get(k, {}) for x in t.get("target", {}).values() for k in ("dependencies", "build-dependencies")]
        return {(v.get("package", d) if isinstance(v, dict) else d) for tab in tables for d, v in tab.items()} & set(pkgdir)

    closure, stack = set(), list(ROOTS)
    while stack:
        n = stack.pop()
        if n not in closure:
            closure.add(n)
            stack.extend(deps(n))
    dirs = {n: os.path.join(dst, pkgdir[n]) for n in closure}
    for n in sorted(closure):
        here = dirs[n]
        if os.path.exists(here):
            shutil.rmtree(here)
        os.makedirs(here)
        shutil.copytree(os.path.join(src, pkgdir[n], "src"), os.path.join(here, "src"))
        for extra in ("build.rs", "README.md"):
            if os.path.exists(os.path.join(src, pkgdir[n], extra)):
                shutil.copy(os.path.join(src, pkgdir[n], extra), here)
        with open(os.path.join(here, "Cargo.toml"), "w") as f:
            f.write(manifest(os.path.join(src, pkgdir[n], "Cargo.toml"), ws, dirs, here))
    for lic in ("LICENSE-MIT", "LICENSE-APACHE"):
        shutil.copy(os.path.join(src, lic), dst)
    print("\n".join(f"{n} {pkgdir[n]}" for n in sorted(closure)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
