# Jenkins Freestyle job

Use one dedicated job named `pdc-a2-fa23-bcs-119`. Jenkins and Docker run on the same Ubuntu VM in this implementation; the job must execute on that VM. `scripts/render_jenkins_jobs.py` generates this job and a one-time `pdc-a2-fa23-bcs-119-bootstrap` job. Both start disabled and bind only credential IDs. The bootstrap job uses a preloaded local workspace to allow initial training before GitHub publication. Both shell entrypoints use a shared `flock` to serialize access to the Kaggle kernel.

Bootstrap versions use `build-initial-<number>`; normal batch versions use `build-<number>`. This keeps model versions distinct even when both jobs have build number 1.

## SCM and triggering

1. Create a **Freestyle project**. Keep concurrent builds disabled. A single kernel and checkpoint dataset must not be used by overlapping jobs.
2. SCM: Git. Repository `https://github.com/Hamad-Raza/pdc-a2-fa23-bcs-119.git`, branch `*/main`. Add a GitHub credential for checkout if private. Do not use a shallow clone: the job needs `HEAD~1`.
3. Build Triggers: **GitHub hook trigger for GITScm polling**.
4. In GitHub repository Settings → Webhooks, add `http://PUBLIC_IP:8080/github-webhook/`, content type `application/json`, push events. This webhook belongs to this repository. Check GitHub's delivery response before testing a batch push.
5. Do not configure a build timeout shorter than the 12-hour Kaggle wait. Dataset processing/build/deploy add time beyond that wait.

## Credential bindings

Create credentials under Manage Jenkins → Credentials, then enable **Use secret text(s) or file(s)** in the job's Build Environment.

| Credential | Jenkins type | Environment variable |
| --- | --- | --- |
| Kaggle API token (ID `kaggle-token`) | Secret text | `KAGGLE_API_TOKEN` |
| Docker Hub read/write token (ID `dockerhub-token`) | Secret text | `DOCKERHUB_TOKEN` |

If Kaggle supplies a legacy key, replace the token binding with a username/password credential: username variable `KAGGLE_USERNAME`, password variable `KAGGLE_KEY`. The username must match the owner in `config/deployment.json`. Do not bind both credential approaches unless required by your Kaggle account.

No credential value belongs in Git, shell source, screenshots, or console output.

Enter credentials through an SSH tunnel when using the HTTP Jenkins installation. From PowerShell in the local repository, keep this connection open:

```powershell
ssh -N -L 127.0.0.1:8081:127.0.0.1:8080 -i .\assignment2.pem -o UserKnownHostsFile=.runtime/known_hosts ubuntu@3.27.168.35
```

Open `http://127.0.0.1:8081`, sign in, then use Manage Jenkins → Credentials → System → Global credentials → Add Credentials. The browser-to-server traffic is carried inside SSH. The public Jenkins URL remains the webhook/grading address.

## Execute shell

Add one Execute shell build step:

```bash
#!/usr/bin/env bash
set -eu
export CI_PYTHON=/opt/pdc-a2/venv/bin/python
bash scripts/jenkins-build.sh
```

Under the shell step's **Advanced** options set **Exit code to set build unstable** to **2**. This marks an exhausted wait allowance as unfinished without calling a queued GPU run a training failure. An explicit Kaggle run error exits 1; an accuracy rejection exits 0. The official [Jenkins Shell API](https://javadoc.jenkins-ci.org/hudson/tasks/Shell.html) documents this behavior.

If using a manually prepared CI environment instead of the setup script, create `.venv-ci` in the job workspace, install `requirements-ci.txt`, and omit `CI_PYTHON` so the wrapper uses `.venv-ci/bin/python`.

Post-build action: archive `.runtime/evidence-*/**` (allow empty archive on no-batch commits). Keep at least one complete console log for the report. The console includes Kaggle states and final deployment/rejection; use the archived notebook log for epoch/GPU details.

## Grader visibility

Manage Jenkins → Security → Authorization: choose **Logged-in users can do anything**, then enable **Allow anonymous read access**, exactly as required by the assignment. Keep administrative writes authenticated. Verify the job page and console log from a logged-out browser.

## What a batch build does

1. Read the latest commit's added/modified CSV under `data/`; exit successfully when absent.
2. Upload its IDs and run configuration as a private Kaggle dataset version; wait until ready.
3. Request `NvidiaTeslaT4` using `kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4`.
4. Poll that specific kernel version while queued/running, for up to 12 hours. Retry temporary status-query errors.
5. Download the completed run, verify its run ID and model/metrics hash, and compare against the live `/accuracy` response.
6. Reject ties/lower accuracy successfully without publishing any Docker image or checkpoint. On improvement, build and test the candidate image, push `latest` and `build-$BUILD_NUMBER`, replace the app, verify readiness, then update the checkpoint dataset.

During grading the instructor pushes `data/batch_01.csv`. Leave Jenkins and the app running and make no student repository pushes until the instructor announces grading has finished.
