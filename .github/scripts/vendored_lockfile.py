#!/usr/bin/env python3
"""The vendored Plonky3 crates' dependencies in the tests' lockfile, run by CI's vendored-tests job.

usage: vendored_lockfile.py TESTS_LOCK MAGNETAR_LOCK VENDORED_DIR

The vendored crates' graph in MAGNETAR_LOCK is the crates of VENDORED_DIR that it has and every package reachable from
them through its dependency lists. Each package of that graph must be in TESTS_LOCK with the same name, version and
source, and each of its dependencies there must be one of its dependencies in TESTS_LOCK, the same package. TESTS_LOCK
may add packages and dependencies: upstream's workspace also builds the crates' dev-dependencies and every feature. No
package of the graph may have a `replace` record in either lockfile: cargo would build the replacement in its place.

Exit status 1 on a missing package or dependency or a replaced package, each printed as a GitHub error annotation.
"""
import glob
import os
import sys
import tomllib


def load(path):
    """The lockfile's packages as {(name, version, source): {dependency, ...}}, with source None for a path package
    (a git source keeps its #commit), and its `replace` records as {(name, version, source): entry}."""
    packages = tomllib.load(open(path, "rb"))["package"]
    ids = {}
    for p in packages:
        ids.setdefault(p["name"], []).append((p["name"], p["version"], p.get("source")))

    def resolve(entry):
        # "name", "name version" or "name version (source)", as much as makes it unique, read as cargo reads it: a
        # name alone must have one version; a source is written without a git commit (#...), and never for a path
        # package, so without one a single path package is the match.
        name, _, rest = entry.partition(" ")
        version, _, source = rest.partition(" ")
        hits = ids.get(name, [])
        if version:
            hits = [i for i in hits if i[1] == version]
        elif len({i[1] for i in hits}) > 1:
            sys.exit(f"{path}: the dependency {entry!r} has no version, and the lockfile has several of {name}")
        if source:
            source = source.removeprefix("(").removesuffix(")")
            hits = [i for i in hits if i[2] is not None and i[2].partition("#")[0] == source]
        elif len(hits) > 1:
            hits = [i for i in hits if i[2] is None]
        if len(hits) != 1:
            sys.exit(f"{path}: the dependency {entry!r} names {len(hits)} packages")
        return hits[0]

    dependencies, replace = {}, {}
    for p in packages:
        package = (p["name"], p["version"], p.get("source"))
        dependencies[package] = {resolve(d) for d in p.get("dependencies", [])}
        if "replace" in p:
            replace[package] = p["replace"]
    return dependencies, replace


def show(package):
    name, version, source = package
    return f"{name} {version} ({source or 'path'})"


def main():
    tests_lock, magnetar_lock, vendored = sys.argv[1:]
    (tests, tests_replaced), (magnetar, magnetar_replaced) = load(tests_lock), load(magnetar_lock)
    manifests = glob.glob(os.path.join(vendored, "*", "Cargo.toml"))
    names = {tomllib.load(open(m, "rb"))["package"]["name"] for m in manifests}
    roots = [p for p in magnetar if p[0] in names and p[2] is None]
    if not roots:
        sys.exit(f"{magnetar_lock} has none of the vendored crates of {vendored}")
    graph, todo = set(roots), list(roots)
    while todo:
        for d in magnetar[todo.pop()] - graph:
            graph.add(d)
            todo.append(d)
    edges = sum(len(magnetar[p]) for p in graph)
    packages_missing = edges_missing = replaced = 0
    for p in sorted(graph, key=show):
        for lockfile, replacements in (("magnetar's", magnetar_replaced), ("the tests'", tests_replaced)):
            if p in replacements:
                print(f"::error::{show(p)} is replaced by {replacements[p]!r} in {lockfile} lockfile")
                replaced += 1
        if p not in tests:
            print(f"::error::{show(p)} is in magnetar's lockfile with the vendored crates, not in the tests' lockfile")
            packages_missing += 1
            continue
        for d in sorted(magnetar[p] - tests[p], key=show):
            print(f"::error::{show(p)} depends on {show(d)} in magnetar's lockfile, not in the tests' lockfile")
            edges_missing += 1
    print(f"magnetar's lockfile: {len(roots)} vendored crates, {len(graph)} packages with their dependencies, {edges} "
          f"dependency edges; the tests' lockfile ({len(tests)} packages) lacks {packages_missing} of the packages and "
          f"{edges_missing} of the edges; {replaced} replace records on the graph's packages")
    return 1 if packages_missing or edges_missing or replaced else 0


if __name__ == "__main__":
    sys.exit(main())
