# Accounts and AWS setup

## 1. Accounts

GitHub: `Hamad-Raza`. Repository name: `pdc-a2-fa23-bcs-119`.

Docker Hub: `hamadsyed848`. Create public repository `fa23-bcs-119-food101` and an access token with read/write permission. Store that token as Jenkins Secret text `dockerhub-token`.

Kaggle username: `syedhamadraza`. Complete phone verification and check that GPU and internet are enabled in a notebook before starting. Generate an API credential from account settings. Prefer the API token credential if offered; Jenkins binds it as `KAGGLE_API_TOKEN`. For a legacy API key, bind the account username and key as `KAGGLE_USERNAME`/`KAGGLE_KEY`. Never paste these into a tracked file.

## 2. Launch EC2

Use an Ubuntu **24.04 LTS x86_64** instance. The assignment requires 4 GB RAM when sharing the VM; **t3.large (2 vCPU, 8 GiB)** gives Docker builds and inference more room. A t3.medium (4 GiB) is the assignment minimum, with less room during image builds. Use approximately 30 GB gp3 storage, a public IPv4 address, and an SSH key pair. EC2, storage, public IPv4, and applicable data/CPU-credit usage can incur charges; review the chosen region's estimate in AWS before launch. No GPU is needed on EC2 because training runs on Kaggle.

Configure inbound security-group rules:

| Port | Purpose | Source |
| --- | --- | --- |
| 22 | SSH | Your current public IP only |
| 8080 | Jenkins, GitHub webhook, grader read access | Reachable by GitHub and grader; initially restrict to your IP during setup |
| 8000 | Food app and grader API | Public for grading |

Keep the server address stable throughout grading. Do not stop or terminate the VM before the instructor's completion announcement.

Share the instance's public IP and the **local path** of the downloaded SSH private key with the assistant. Do not share the key contents. Ubuntu's SSH username is `ubuntu`.

References: [AWS T3 specifications](https://aws.amazon.com/ec2/instance-types/t3/), [AWS EC2 pricing](https://aws.amazon.com/ec2/pricing/on-demand/).

## 3. Install the server

After the repository is available on GitHub, connect and clone it:

```bash
git clone https://github.com/Hamad-Raza/pdc-a2-fa23-bcs-119.git
cd pdc-a2-fa23-bcs-119
sudo bash scripts/setup-ubuntu.sh
```

For a private repository authenticate using GitHub's supported Git credential flow; do not place a token in the clone URL. Alternatively, transfer the repository files using SCP before the first push.

The script installs Docker, Java 21, Jenkins LTS, and an isolated Kaggle CLI. Open `http://PUBLIC_IP:8080`, read the initial password privately on the VM with `sudo cat /var/lib/jenkins/secrets/initialAdminPassword`, and complete the setup wizard. Install suggested plugins plus GitHub and Credentials Binding if missing. Create an administrator account and set Jenkins URL to its reachable public address.

Confirm the Jenkins account can use Docker:

```bash
sudo -u jenkins docker info
/opt/pdc-a2/venv/bin/kaggle kernels push --help
```

Docker-group membership is not granted by default. After explicit approval, `sudo bash scripts/setup-ubuntu.sh --grant-jenkins-docker` grants only the Jenkins service account Docker access and restarts Jenkins. This gives Jenkins jobs root-equivalent control of the assignment VM. The SSH account uses `sudo docker` when administrative Docker access is needed.

## 4. Configure this repository

Once Kaggle username and server IP are known, run locally and include these non-secret files in the implementation push:

```bash
python scripts/configure.py --kaggle-user syedhamadraza --github-user Hamad-Raza --docker-user hamadsyed848 --app-url http://PUBLIC_IP:8000
```

This creates `config/deployment.json` and updates `kaggle/kernel-metadata.json`. Secrets remain in Jenkins Credentials. Continue with [JENKINS.md](JENKINS.md).

## 5. Train and deploy the first model

The prepared **bootstrap Freestyle job**, `pdc-a2-fa23-bcs-119-bootstrap`, uses the uploaded local workspace and no SCM or webhook trigger. It is disabled until both service credentials are added. Its workspace is `/var/lib/jenkins/workspace/pdc-a2-fa23-bcs-119-bootstrap`. It has the same credential bindings as the main job and runs:

```bash
#!/usr/bin/env bash
set -eu
export CI_PYTHON=/opt/pdc-a2/venv/bin/python
bash scripts/bootstrap-build.sh
```

The prepared job already sets unstable exit code to `2` and prevents concurrent builds. Both jobs also share a process lock around Kaggle operations. Add Secret text credentials with IDs `kaggle-token` and `dockerhub-token`, enable only the bootstrap job, start it once, inspect the Kaggle log for exactly two T4 GPUs, and wait for measured training results. Disable the bootstrap job after a successful deployment.

The first run creates the two private Kaggle datasets and attaches them together with Food-101. After completion, copy generated `train.txt` and `test.txt` from the bootstrap job workspace into the local repository and push them **before the grading freeze**. These are lists of IDs, not images. Archive `.runtime/evidence-*/**` in the bootstrap job as well.

Check the deployed API, measured initial accuracy, training time, model version, Docker Hub tags, and class prediction. If results miss the rubric, tune and rerun before grading; preserve real evidence rather than editing metric values.

## 6. Practice and submission

Create a training-only batch:

```bash
python scripts/make_batch.py --rows 1000
```

Before grading, push only that batch in a new commit and watch the webhook-triggered main job. A rejected model is an expected successful outcome if its measured accuracy does not improve. Capture screenshots throughout the run. Invite the instructor, submit the form/report, then freeze student pushes and keep the VM running.
