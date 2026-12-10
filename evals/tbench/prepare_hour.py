# AI_OWNED
"""Reproduce the frozen, timeout-only six-task subset; never runs a model or oracle."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, re, shutil, subprocess, tomllib

COMMIT = "12b7565679ce5006230b820666353673a133db93"
REPOSITORY = "https://github.com/harbor-framework/terminal-bench-2-1.git"
TASKS = [
    ("fix-git", "Short Git reflog/recovery/merge task; shell-only, no service."),
    ("raman-fitting", "Small supplied scientific dataset and numerical fitting; CPU-only, no remote dataset."),
    ("prove-plus-comm", "Small Coq proof repair and compile; prebuilt compiler, no interactive UI."),
    ("constraints-scheduling", "Local ICS parsing and constraint reasoning; no external calendars or credentials."),
    ("openssl-selfsigned-cert", "Local certificate generation/permissions/verification; no deployed server or external service."),
    ("cobol-modernization", "Small self-contained program migration with deterministic file-output checks."),
]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def files(path):
    return {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(path.rglob("*")) if p.is_file()}


def shorten(original):
    section = ""
    edits, lines = [], []
    fields = {("agent", "timeout_sec"):180.0, ("verifier", "timeout_sec"):120.0,
              ("environment", "build_timeout_sec"):180.0}
    for line in original.splitlines(keepends=True):
        match = re.match(r"^\[([^\]]+)\]", line)
        if match:
            section = match.group(1)
        key = line.split("=", 1)[0].strip()
        if (section, key) in fields:
            old = float(line.split("=", 1)[1].strip())
            value = fields[(section, key)]
            edits.append({"file":"task.toml","field":section+"."+key,"old":old,"new":value})
            line = key + " = " + str(value) + "\n"
        lines.append(line)
    if len(edits) != 3:
        raise ValueError("Expected exactly three timeout edits")
    return "".join(lines), edits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    actual = subprocess.check_output(["git","rev-parse","HEAD"], cwd=source, text=True).strip()
    if actual != COMMIT:
        raise ValueError("Source must be checked out at the frozen upstream commit")
    if subprocess.check_output(["git","status","--porcelain"],cwd=source,text=True).strip():
        raise ValueError("Upstream source must be clean")
    rows = []
    for name, reason in TASKS:
        src, dest = source/"tasks"/name, output/"tasks"/name
        if any(p.is_symlink() for p in src.rglob("*")):
            raise ValueError("Unexpected symlink in frozen task")
        before = files(src)
        text, edits = shorten((src/"task.toml").read_text())
        if args.verify_existing:
            if (dest/"task.toml").read_text() != text:
                raise ValueError("Frozen timeout file differs: " + name)
        else:
            if dest.exists():
                raise FileExistsError(dest)
            shutil.copytree(src,dest,symlinks=True)
            (dest/"task.toml").write_text(text)
        after = files(dest)
        if set(before) != set(after) or any(before[k]!=after[k] for k in before if k!="task.toml"):
            raise ValueError("Unexpected non-timeout file change: " + name)
        parsed = tomllib.loads(text); metadata = parsed["metadata"]; environment = parsed["environment"]
        if environment["gpus"] != 0 or metadata["expert_time_estimate_min"] > 25:
            raise ValueError("Selection criteria changed")
        rows.append({
            "name":name,"task_name":parsed["task"]["name"],"path":str(dest),"upstream_path":str(src),
            "category":metadata["category"],"difficulty":metadata["difficulty"],
            "expert_time_estimate_min":metadata["expert_time_estimate_min"],"selection_reason":reason,
            "cpu_only":True,"cpus":environment["cpus"],"memory_mb":environment["memory_mb"],
            "docker_image":environment["docker_image"],"original_tree_sha256":digest(before),
            "frozen_tree_sha256":digest(after),"file_sha256_original":before,
            "file_sha256_frozen":after,"edits":edits})
    subset_hash = digest([{k:r[k] for k in ("name","frozen_tree_sha256")} for r in rows])
    if args.verify_existing:
        saved = json.loads((output/"selection.json").read_text())
        if saved["tasks"] != rows or saved["subset_sha256"] != subset_hash:
            raise ValueError("Recorded frozen membership or hash differs")
        print(json.dumps({"verified":True,"tasks":len(rows),"subset_sha256":subset_hash}))
        return
    selection = {
        "schema_version":1,"created_utc":datetime.now(timezone.utc).isoformat(),
        "subset_id":"terminal-hour-six-v1","status":"frozen_pending_oracle",
        "upstream_repository":REPOSITORY,"upstream_commit":COMMIT,"upstream_version":"Terminal-Bench2.1",
        "criteria":{"expert_time_max_minutes":25,"selection_before_model_scores":True,
                    "scoring_results_not_used_for_selection":True,"cpu_only":True,"shell_compatible":True,
                    "avoid_persistent_services_and_interactive_UI":True,
                    "replacement_policy":"Only oracle or infrastructure failure; record replacement reason before model runs."},
        "task_directory":str(output/"tasks"),"task_count":6,"task_names":[name for name,_ in TASKS],
        "timeouts":{"agent_seconds":180,"verifier_seconds":120,"environment_build_seconds":180,
                    "agent_setup_seconds":180,
                    "agent_setup_encoding":"Harbor AgentConfig.override_setup_timeout_sec in per-run config; task schema has no setup-timeout field."},
        "tasks":rows,"subset_sha256":subset_hash,
        "instructions_verifiers_solutions_environment_unchanged":True,
        "task_file_edits_only":["agent.timeout_sec","verifier.timeout_sec","environment.build_timeout_sec"],
        "oracle":{"agent":"oracle","concurrency":2,"attempts":1,"max_retries":0,
                  "overall_limit_seconds":900,"model_calls":False}}
    (output/"selection.json").write_text(json.dumps(selection,indent=2)+"\n")
    config={"schema_version":1,"job_name":"oracle-initial","jobs_dir":str(output/"oracle"),
            "n_concurrent_trials":2,"n_samples":1,"retry":{"max_retries":0},
            "agents":[{"name":"oracle","override_timeout_sec":180,"override_setup_timeout_sec":180}],
            "datasets":[{"path":str(output/"tasks")}],"verifier":{"override_timeout_sec":120},
            "environment":{"type":"docker","delete":True}}
    (output/"oracle-config.json").write_text(json.dumps(config,indent=2)+"\n")
    print(json.dumps({"selection":str(output/"selection.json"),"subset_sha256":subset_hash}))


if __name__ == "__main__":
    main()
