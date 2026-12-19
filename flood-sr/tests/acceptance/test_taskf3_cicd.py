import os
from pathlib import Path
import shutil
import stat
import subprocess

import pytest
import yaml

from floodsr.config import CONFIG_DIR

PROJECT = CONFIG_DIR.parent
REPO_ROOT = PROJECT.parent
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
SCRIPTS = PROJECT / "scripts"


def _load_yaml(path: Path) -> dict:
    # YAML 1.1 parses bare `on:` as boolean True.
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if True in data and "on" not in data:
        data["on"] = data.pop(True)
    return data


def test_ci_workflow_runs_cpu_tests_on_github_hosted_runner():
    ci = _load_yaml(WORKFLOWS / "ci.yml")
    triggers = ci["on"]
    assert "push" in triggers and "pull_request" in triggers
    jobs = ci["jobs"]
    assert jobs, "ci.yml must define at least one job"
    for job in jobs.values():
        runs_on = job["runs-on"]
        assert runs_on == "ubuntu-latest"
        assert "self-hosted" not in str(runs_on)
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    assert "3.12" in text
    assert "https://download.pytorch.org/whl/cpu" in text
    assert "pytest -o addopts= -q" in text


def test_deploy_workflow_never_triggers_on_pr_or_fork():
    deploy = _load_yaml(WORKFLOWS / "deploy.yml")
    triggers = deploy["on"]
    assert "pull_request" not in triggers
    assert "pull_request_target" not in triggers
    assert "workflow_dispatch" in triggers
    assert "workflow_run" in triggers or "push" in triggers

    deploy_job = deploy["jobs"]["deploy"]
    runs_on = deploy_job["runs-on"]
    assert "self-hosted" in runs_on and "homeserver" in runs_on
    cond = str(deploy_job.get("if", ""))
    assert "github.event.repository.private" in cond
    if "workflow_run" in triggers:
        assert "github.event.workflow_run.conclusion == 'success'" in cond
        assert "github.event.workflow_run.event == 'push'" in cond
        assert "github.event.workflow_run.head_branch == 'main'" in cond
        assert "github.event.workflow_run.head_repository.full_name == github.repository" in cond
    conc = deploy_job.get("concurrency") or deploy.get("concurrency")
    assert conc and (conc == "deploy-homeserver" or conc.get("group") == "deploy-homeserver")

    run_text = "\n".join(s.get("run", "") for s in deploy_job["steps"])
    assert "git status --porcelain" in run_text
    assert "DEPLOY_SHA" in run_text
    assert "flood-sr/scripts/smoke.sh" in run_text


@pytest.mark.parametrize("name", ["install_runner.sh", "smoke.sh"])
def test_shell_scripts_use_lf_and_pass_bash_syntax_check(name):
    script = SCRIPTS / name
    raw = script.read_bytes()
    assert b"\r\n" not in raw, f"{name} must use LF line endings"
    if shutil.which("bash"):
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr


def _setup_fake_runner(tmp_path: Path, *, bom: bool = False):
    fake_home = tmp_path / "home"
    runner_dir = fake_home / "actions-runner"
    bin_dir = runner_dir / "bin"
    fake_bin = tmp_path / "fakebin"
    bin_dir.mkdir(parents=True)
    fake_bin.mkdir(parents=True)

    runsvc_src = bin_dir / "runsvc.sh"
    runsvc_src.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    runsvc_src.chmod(0o755)

    enc = "utf-8-sig" if bom else "utf-8"
    config_sh = runner_dir / "config.sh"
    config_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "url=''\n"
        "while [[ $# -gt 0 ]]; do\n"
        "  if [[ $1 == --url ]]; then url=$2; shift 2; else shift; fi\n"
        "done\n"
        f"python3 -c 'import json, sys; open(\".runner\", \"w\", encoding=\"{enc}\").write(json.dumps({{\"gitHubUrl\": sys.argv[1]}}))' \"$url\"\n",
        encoding="utf-8",
    )
    config_sh.chmod(0o755)

    fake_systemctl = fake_bin / "systemctl"
    fake_systemctl.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_systemctl.chmod(0o755)

    env = {**os.environ, "HOME": str(fake_home), "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"}
    return fake_home, env


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_install_runner_execstart_target_exists_and_is_executable(tmp_path):
    # Actions runner tarballs ship ./bin/runsvc.sh, not ./runsvc.sh.
    fake_home, env = _setup_fake_runner(tmp_path, bom=False)
    repo_url = "https://github.com/cyborgkid0110/flood-super-resolution"

    res = subprocess.run(
        ["bash", str(SCRIPTS / "install_runner.sh"), repo_url, "FAKE_TOKEN"],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert res.returncode == 0, res.stderr

    unit = fake_home / ".config" / "systemd" / "user" / "flood-sr-runner.service"
    assert unit.is_file(), "systemd user unit was not created"
    exec_lines = [l.split("=", 1)[1].strip() for l in unit.read_text().splitlines() if l.startswith("ExecStart=")]
    assert len(exec_lines) == 1
    exec_target = Path(exec_lines[0].replace("%h", str(fake_home)))
    assert exec_target.is_file(), f"ExecStart target does not exist: {exec_target}"
    assert bool(exec_target.stat().st_mode & stat.S_IXUSR), f"ExecStart target is not executable: {exec_target}"


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_install_runner_idempotent_with_utf8_bom_runner(tmp_path):
    # Real .NET actions/runner writes .runner with a UTF-8 BOM.
    _, env = _setup_fake_runner(tmp_path, bom=True)
    repo_url = "https://github.com/cyborgkid0110/flood-super-resolution"

    first = subprocess.run(
        ["bash", str(SCRIPTS / "install_runner.sh"), repo_url, "FAKE_TOKEN"],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert first.returncode == 0, first.stderr

    second = subprocess.run(
        ["bash", str(SCRIPTS / "install_runner.sh"), repo_url, "FAKE_TOKEN"],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert second.returncode == 0, second.stderr


def test_smoke_script_uses_current_config_keys():
    smoke = (SCRIPTS / "smoke.sh").read_text(encoding="utf-8")
    base_cfg = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text(encoding="utf-8"))
    if "amp_dtype" in base_cfg.get("system", {}) and "amp" not in base_cfg["system"]:
        assert "system.amp=" not in smoke, "smoke.sh still passes removed system.amp= override"
