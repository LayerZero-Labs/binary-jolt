"""Find a retained, phase-instrumented corpus executable for the exact target."""
import json
import os
import subprocess
import sys
import time


def api(endpoint):
    return json.loads(subprocess.check_output(["gh", "api", endpoint], text=True))


def find(repo, sha):
    root = f"repos/{repo}/actions"
    name = f"trace-corpus-rss-{sha}"
    for page in range(1, 101):
        artifacts = api(f"{root}/artifacts?name={name}&per_page=100&page={page}")["artifacts"]
        for artifact in artifacts:
            if artifact["expired"] or artifact["name"] != name:
                continue
            run_id = artifact["workflow_run"]["id"]
            run = api(f"{root}/runs/{run_id}")
            if run["head_repository"]["full_name"] != repo or run["path"] != ".github/workflows/full-tests.yml":
                continue
            # Only contributors with write access can dispatch the explicit baseline build.
            if run["head_sha"] == sha or run["event"] == "workflow_dispatch":
                return run_id, artifact["id"]
        if len(artifacts) < 100:
            break
    return None


def equivalent_sources(repo, sha):
    # A rebase merge can give the target a new commit ID with the identical Git tree.
    tree = api(f"repos/{repo}/git/commits/{sha}")["tree"]["sha"]
    sources = [sha]
    for pr in api(f"repos/{repo}/commits/{sha}/pulls?per_page=100"):
        if pr.get("merged_at") and pr["merge_commit_sha"] == sha:
            source = pr["head"]["sha"]
            if source != sha and api(f"repos/{repo}/git/commits/{source}")["tree"]["sha"] == tree:
                sources.append(source)
    return sources


if __name__ == "__main__":
    repo, sha = sys.argv[1:]
    candidates = equivalent_sources(repo, sha)
    for attempt in range(121):
        for source in candidates:
            bundle = find(repo, source)
            if bundle:
                break
        if bundle:
            with open(os.environ["GITHUB_OUTPUT"], "a") as out:
                print(f"source={source}", file=out)
                print(f"run={bundle[0]}", file=out)
                print(f"id={bundle[1]}", file=out)
            print(f"Target {sha}, build source {source}: run {bundle[0]}, artifact {bundle[1]}")
            break
        if attempt == 120:
            sys.exit(f"No retained phase-instrumented build for target {sha}.")
        time.sleep(15)
