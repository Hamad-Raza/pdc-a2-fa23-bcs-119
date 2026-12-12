"""Jenkins orchestration. Uses stdlib plus the Kaggle CLI; no GPU on Jenkins."""
import argparse
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.artifact import validate_artifact, validate_metrics


class WaitExpired(RuntimeError):
    """Exit 2 is configured as UNSTABLE in the Jenkins Freestyle shell step."""


def command(args, *, check=True, input_text=None, quiet=False, env=None):
    result = subprocess.run([str(a) for a in args], cwd=ROOT, text=True,
                            input=input_text, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=env, timeout=1800)
    if result.stdout and not quiet:
        print(result.stdout.rstrip(), flush=True)
    if check and result.returncode:
        raise RuntimeError(f"{args[0]} {args[1]} failed (exit {result.returncode})")
    return result


def status_value(output):
    match = re.search(r'(?:has\s+status|"status"\s*:)\s*[\"\x27]([^\"\x27]+)', output, re.I)
    value = match.group(1) if match else output.strip()
    return value.rsplit(".", 1)[-1].lower().strip()


def submitted_kernel_reference(output, configured_id):
    version = re.search(r"Kernel version (\d+) successfully pushed", output)
    if not version or "not valid" in output:
        raise RuntimeError("Kaggle did not confirm a valid kernel version")
    returned = re.search(r"https://(?:www\.)?kaggle\.com/code/([^/\s]+)/([^/\s?#]+)", output)
    kernel = "/".join(returned.groups()) if returned else configured_id
    if kernel.split("/")[0] != configured_id.split("/")[0]:
        raise ValueError("Kaggle returned a notebook owned by a different account")
    return kernel + "/" + version.group(1)


def wait_for_kaggle(kind, reference, *, seconds=43200, interval=60,
                    runner=command, clock=time.monotonic, sleep=time.sleep):
    deadline = clock() + seconds
    last = "unknown"
    while True:
        try:
            result = runner(["kaggle", kind, "status", reference], check=False)
        except (subprocess.TimeoutExpired, OSError):
            # A hung CLI/network request does not mean Kaggle failed the run.
            result = None
        if result is not None and result.returncode == 0:
            last = status_value(result.stdout)
            if last in ("complete", "completed", "ready", "active"):
                return
            if last in ("error", "failed", "failure", "cancelled", "canceled"):
                raise RuntimeError(f"Kaggle reports {last} for {reference}")
        else:
            # A temporary API/network failure is not a failed GPU run.
            last = "status temporarily unavailable"
        remaining = deadline - clock()
        if remaining <= 0:
            raise WaitExpired(f"Waiting allowance ended for {reference}; last status: {last}. "
                              "No model was deployed. This is not a Kaggle training error.")
        print(f"Waiting for {reference}: {last}; {remaining/3600:.2f} hours remaining", flush=True)
        sleep(min(interval, remaining))


def latest_batch(runner=command):
    parent = runner(["git", "rev-parse", "--verify", "HEAD~1"], check=False, quiet=True)
    args = ["git", "diff", "--name-only", "--diff-filter=AM", "HEAD~1", "HEAD", "--", "data/"] if parent.returncode == 0 else [
        "git", "diff-tree", "--root", "--no-commit-id", "--name-only", "--diff-filter=AM", "-r", "HEAD", "--", "data/",
    ]
    output = runner(args, quiet=True).stdout
    files = [Path(line) for line in output.splitlines() if line.startswith("data/") and line.endswith(".csv")]
    if len(files) > 1:
        raise ValueError("Latest commit changes multiple batch CSVs; push one batch per commit")
    return files[0] if files else None


def dataset_metadata(folder, reference, title):
    folder.mkdir(parents=True, exist_ok=True)
    payload = {"id": reference, "title": title, "licenses": [{"name": "other"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(payload, indent=2) + "\n")


def owned_dataset_refs(expected_user):
    # Query the authenticated account rather than treating a hidden private slug's
    # 403 status as an authentication failure. Only account/ID metadata is emitted.
    script = '''import json
from kaggle import api
api.authenticate()
refs = []
page = None
while True:
    result = api.dataset_list_with_response(mine=True, page_size=200, page_token=page)
    refs.extend(item.ref for item in (result.datasets or []))
    page = result.next_page_token
    if not page:
        break
print(json.dumps({"username": api.get_config_value("username"), "datasets": refs}))
'''
    result = command([sys.executable, "-c", script], quiet=True)
    data = json.loads(result.stdout)
    if data.get("username") != expected_user:
        raise RuntimeError("Kaggle token account does not match configured owner " + expected_user)
    return set(data["datasets"])


def create_or_version(folder, reference, message, settings, *, allow_create=False):
    if allow_create and reference not in owned_dataset_refs(settings["kaggle_username"]):
        command(["kaggle", "datasets", "create", "-p", folder, "--keep-tabular"])
        wait_for_kaggle("datasets", reference, seconds=settings["kaggle_wait_seconds"], interval=settings["poll_seconds"])
        return
    result = command(["kaggle", "datasets", "status", reference], check=False)
    if result.returncode == 0:
        command(["kaggle", "datasets", "version", "-p", folder, "-m", message, "--keep-tabular"])
    else:
        raise RuntimeError(f"Cannot access dataset {reference}. Check credentials and run bootstrap first.")
    wait_for_kaggle("datasets", reference, seconds=settings["kaggle_wait_seconds"], interval=settings["poll_seconds"])


def live_metrics(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/accuracy", timeout=15) as response:
            payload = json.load(response)
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        print("App is unavailable; using baseline accuracy 0", flush=True)
        return None
    # A malformed response is a configuration error, not permission to replace a healthy model.
    return validate_metrics(payload)


def should_deploy(candidate, baseline):
    validate_metrics(candidate)
    return candidate["accuracy"] > (baseline["accuracy"] if baseline else 0)


def model_version(build_number, initial=False):
    build = build_number or datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", build):
        raise ValueError("Invalid build number for Docker tag")
    # Bootstrap and batch Freestyle jobs have independent BUILD_NUMBER counters.
    return "build-" + ("initial-" if initial else "") + build


def verify_dockerhub_access(settings):
    token = os.environ.get("DOCKERHUB_TOKEN", "").strip()
    if not token:
        raise RuntimeError("The dockerhub-token credential is empty")
    username = settings["dockerhub_username"]
    repository = username + "/fa23-bcs-119-food101"
    query = urllib.parse.urlencode({"service": "registry.docker.io", "scope": "repository:" + repository + ":pull,push"})
    authorization = base64.b64encode((username + ":" + token).encode()).decode()
    request = urllib.request.Request("https://auth.docker.io/token?" + query,
                                     headers={"Authorization": "Basic " + authorization})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.load(response)
        bearer = payload.get("token") or payload.get("access_token")
        segment = bearer.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4)))
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Docker Hub rejected its credential (HTTP {error.code}); check the username and token") from None
    except (ValueError, KeyError, IndexError, AttributeError):
        raise RuntimeError("Could not verify Docker Hub repository permissions") from None
    granted = set()
    for access in claims.get("access", []):
        if access.get("type") == "repository" and access.get("name") == repository:
            granted.update(access.get("actions", []))
    if not {"pull", "push"} <= granted:
        raise RuntimeError("Docker Hub token needs read/write access to " + repository)
    print("Docker Hub repository read/write access verified", flush=True)


def verify_services(settings):
    errors = []
    try:
        verify_dockerhub_access(settings)
    except (RuntimeError, OSError) as error:
        errors.append(str(error))
    result = command(["kaggle", "datasets", "list", "--mine", "--page-size", "1"], check=False, quiet=True)
    if result.returncode:
        errors.append("Kaggle credential check failed; check the kaggle-token API token in Jenkins")
    else:
        print("Kaggle API credential verified", flush=True)
    if errors:
        raise RuntimeError("; ".join(errors))


def wait_for_app(url, expected_version, *, attempts=60):
    for _ in range(attempts):
        try:
            with urllib.request.urlopen(url + "/accuracy", timeout=5) as response:
                payload = json.load(response)
            if payload["model_version"] == expected_version:
                return
        except (urllib.error.URLError, OSError, ValueError, KeyError):
            pass
        time.sleep(2)
    raise RuntimeError(f"App did not become healthy at {url}")


def deploy(output, metrics, settings, workspace):
    image = f"{settings['dockerhub_username']}/fa23-bcs-119-food101"
    versioned = f"{image}:{metrics['model_version']}"
    name, port = settings["container_name"], settings["app_port"]
    target = ROOT / "artifacts"
    target.mkdir(exist_ok=True)
    for filename in ("model.pt", "metrics.json"):
        shutil.copy2(output / filename, target / filename)
    command(["docker", "build", "-t", versioned, "-t", image + ":latest", "."])
    # Test the exact image before stopping the live container or publishing a checkpoint.
    candidate = name + "-candidate"
    command(["docker", "rm", "-f", candidate], check=False, quiet=True)
    try:
        command(["docker", "run", "-d", "--name", candidate, "-p", f"127.0.0.1:{port+1}:8000", versioned])
        wait_for_app(f"http://127.0.0.1:{port+1}", metrics["model_version"])
    finally:
        command(["docker", "rm", "-f", candidate], check=False)
    token = os.environ.get("DOCKERHUB_TOKEN")
    if not token:
        raise RuntimeError("Bind DOCKERHUB_TOKEN using Jenkins Credentials")
    docker_env = os.environ.copy()
    docker_env["DOCKER_CONFIG"] = str(workspace / "docker-auth")
    command(["docker", "login", "--username", settings["dockerhub_username"], "--password-stdin"],
            input_text=token, env=docker_env)
    try:
        command(["docker", "push", versioned], env=docker_env)
        command(["docker", "push", image + ":latest"], env=docker_env)
    finally:
        command(["docker", "logout"], check=False, quiet=True, env=docker_env)
    previous = command(["docker", "inspect", "--format", "{{.Image}}", name], check=False, quiet=True)
    old_image = previous.stdout.strip() if previous.returncode == 0 else None
    command(["docker", "rm", "-f", name], check=False)
    try:
        command(["docker", "run", "-d", "--name", name, "--restart", "always", "-p", f"{port}:8000", versioned])
        wait_for_app(f"http://127.0.0.1:{port}", metrics["model_version"])
    except Exception:
        command(["docker", "rm", "-f", name], check=False)
        if old_image:
            command(["docker", "run", "-d", "--name", name, "--restart", "always", "-p", f"{port}:8000", old_image])
        raise
    # Advance the checkpoint only after the accepted model is serving successfully.
    checkpoint = workspace / "checkpoint"
    reference = f"{settings['kaggle_username']}/{settings['checkpoint_dataset_slug']}"
    dataset_metadata(checkpoint, reference, "FA23-BCS-119 Food101 Checkpoint")
    for filename in ("model.pt", "metrics.json"):
        shutil.copy2(output / filename, checkpoint / filename)
    create_or_version(checkpoint, reference, metrics["model_version"], settings)
    print("model deployed", flush=True)


def finish_training(settings, run_config, reference, workspace, *, initial=False, batch=None):
    wait_for_kaggle("kernels", reference, seconds=settings["kaggle_wait_seconds"], interval=settings["poll_seconds"])
    output = workspace / "output"
    output.mkdir()
    command(["kaggle", "kernels", "output", reference, "-p", output, "--force"])
    metrics = validate_artifact(output)
    if metrics.get("run_id") != run_config["run_id"] or metrics["model_version"] != run_config["model_version"]:
        raise ValueError("Downloaded artifacts are not from the submitted training run")
    expected_batch = batch.stem if batch else "none"
    if metrics["trained_on_batch"] != expected_batch:
        raise ValueError("Downloaded model was trained on the wrong batch")
    if initial:
        for filename in ("train.txt", "test.txt"):
            shutil.copy2(output / filename, ROOT / filename)
    evidence = ROOT / ".runtime" / ("evidence-" + run_config["model_version"])
    evidence.mkdir(exist_ok=True)
    shutil.copy2(output / "metrics.json", evidence / "metrics.json")
    for logfile in output.glob("*.log"):
        shutil.copy2(logfile, evidence / logfile.name)
    baseline = live_metrics(os.environ.get("APP_URL", settings["app_url"]))
    if baseline:
        for key in ("gpus", "train_minutes"):
            if baseline[key] != metrics[key]:
                raise ValueError(f"Initial training field changed on retrain: {key}")
    if not should_deploy(metrics, baseline):
        print("model rejected", flush=True)
        return
    deploy(output, metrics, settings, workspace)


def resume():
    pending = ROOT / ".runtime/pending-run.json"
    state = json.loads(pending.read_text())
    settings = json.loads((ROOT / "config/deployment.json").read_text())
    reference = state["reference"]
    if not reference.startswith(settings["kaggle_username"] + "/") or not re.fullmatch(r"[A-Za-z0-9_-]+/[a-z0-9_-]+/\d+", reference):
        raise ValueError("Saved Kaggle run does not belong to the configured account")
    verify_services(settings)
    print("Resuming submitted Kaggle run:", reference, flush=True)
    with tempfile.TemporaryDirectory(prefix="resume-", dir=ROOT / ".runtime") as directory:
        finish_training(settings, state["run_config"], reference, Path(directory),
                        initial=state["initial"], batch=Path(state["batch"]) if state["batch"] else None)
    pending.unlink()


def run(initial=False):
    batch = None if initial else latest_batch()
    if not initial and batch is None:
        print("No added or changed batch CSV in the latest commit; nothing to retrain.", flush=True)
        return
    pending = ROOT / ".runtime/pending-run.json"
    if pending.exists():
        state = json.loads(pending.read_text())
        if state["initial"] != initial or state["batch"] != (str(batch) if batch else None):
            raise RuntimeError("A different Kaggle run is pending; finish it before submitting a new batch")
        resume()
        return
    settings_path = ROOT / "config/deployment.json"
    if not settings_path.exists():
        raise ValueError("Run scripts/configure.py with your usernames and app URL first")
    settings = json.loads(settings_path.read_text())
    if "YOUR_" in json.dumps(settings):
        raise ValueError("Replace placeholder account details using scripts/configure.py")
    if not 0 < settings["kaggle_wait_seconds"] <= 43200 or settings["poll_seconds"] <= 0:
        raise ValueError("Configure a positive polling interval and a wait of at most 12 hours")
    help_output = command(["kaggle", "kernels", "push", "--help"], quiet=True).stdout
    if "--accelerator" not in help_output:
        raise RuntimeError("Upgrade the Kaggle CLI: --accelerator is required")
    verify_services(settings)
    run_id = uuid.uuid4().hex
    version = model_version(os.environ.get("BUILD_NUMBER"), initial=initial)
    runtime = ROOT / ".runtime"
    runtime.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="build-", dir=runtime) as directory:
        workspace = Path(directory)
        batch_folder = workspace / "batch"
        batch_ref = f"{settings['kaggle_username']}/{settings['batch_dataset_slug']}"
        checkpoint_ref = f"{settings['kaggle_username']}/{settings['checkpoint_dataset_slug']}"
        dataset_metadata(batch_folder, batch_ref, "FA23-BCS-119 Food101 Batches")
        for source in (ROOT / "config/FA23-BCS-119.json", ROOT / "split.py"):
            shutil.copy2(source, batch_folder / source.name)
        if batch:
            shutil.copy2(ROOT / batch, batch_folder / batch.name)
        run_config = {
            "run_id": run_id, "model_version": version,
            "batch_file": batch.name if batch else None, "replay_seed": int(run_id[:8], 16),
            "training": {key: settings[key] for key in (
                "initial_epochs", "retrain_epochs", "replay_size", "batch_size", "workers", "learning_rate")},
        }
        if settings.get('cache_images',False):
            run_config['training']['cache_images']=True
        if settings.get('distributed',False):
            run_config['training']['distributed']=True
            shutil.copy2(ROOT/'kaggle/ddp_worker.py',batch_folder/'ddp_worker.py')
        (batch_folder / "run.json").write_text(json.dumps(run_config, indent=2) + "\n")
        create_or_version(batch_folder, batch_ref, "Run " + run_id, settings, allow_create=initial)
        if initial:
            if checkpoint_ref not in owned_dataset_refs(settings["kaggle_username"]):
                placeholder = workspace / "empty-checkpoint"
                dataset_metadata(placeholder, checkpoint_ref, "FA23-BCS-119 Food101 Checkpoint")
                (placeholder / "README.txt").write_text("Initial training has not produced a model yet.\n")
                create_or_version(placeholder, checkpoint_ref, "Initialize checkpoint", settings, allow_create=True)
            else:
                wait_for_kaggle("datasets", checkpoint_ref, seconds=settings["kaggle_wait_seconds"], interval=settings["poll_seconds"])
        metadata = json.loads((ROOT / "kaggle/kernel-metadata.json").read_text())
        expected_sources = ["dansbecker/food-101", batch_ref, checkpoint_ref]
        if metadata["dataset_sources"] != expected_sources:
            raise ValueError("Kaggle sources do not match deployment settings; rerun configure.py")
        result = command(["kaggle", "kernels", "push", "-p", "kaggle/", "--accelerator", "NvidiaTeslaT4"])
        reference = submitted_kernel_reference(result.stdout, metadata["id"])
        print("Submitted Kaggle run:", reference, flush=True)
        pending.write_text(json.dumps({"reference":reference, "run_config":run_config, "initial":initial,
                                      "batch":str(batch) if batch else None}, indent=2) + "\n")
        finish_training(settings, run_config, reference, workspace, initial=initial, batch=batch)
        pending.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("bootstrap", "run", "resume", "batch-check"))
    args = parser.parse_args()
    try:
        if args.action == 'batch-check':
            batch=latest_batch()
            if batch is None:
                print('No added or changed batch CSV in the latest commit; nothing to retrain.',flush=True)
                raise SystemExit(3)
            print('Detected batch:',batch,flush=True)
            return
        if args.action == "resume":
            resume()
        else:
            run(initial=args.action == "bootstrap")
    except WaitExpired as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"Pipeline error: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
