# PDC Assignment 2 — FA23-BCS-119

Food-101 classification with two Kaggle T4 GPUs, a Dockerized FastAPI service, and Jenkins automatic retraining.

Student: **SYED HAMAD RAZA TAQI**, **FA23-BCS-119**.

## Implementation status

The project is installed on an Ubuntu 24.04 EC2 server at `3.27.168.35`. Jenkins, Docker, Java 21, and the Kaggle CLI are ready; two Freestyle jobs are prepared. Automated tests cover personal splitting, API inference, credentials, deployment decisions, and queue handling. The first build authenticates Kaggle and verifies Docker Hub read/write permission before requesting GPU training. Current measured state: the initial model (18 epochs, DistributedDataParallel on two T4 GPUs) took 47.59 minutes and reached 84.68% test accuracy, with a measured 1.86x one-GPU/two-GPU epoch speedup. A pushed practice batch automatically triggered Jenkins build #9, which retrained to 85.23% and printed "model deployed" (version `build-9`). An earlier initial attempt with `DataParallel` (229.38 minutes, 0.93x) was superseded before grading; its real evidence is kept under `report/evidence/attempts/original/`.

GitHub owner: `Hamad-Raza`. Docker Hub owner: `hamadsyed848`. Kaggle owner: `syedhamadraza`. The non-secret deployment configuration points to `http://3.27.168.35:8000`.

## Architecture

```mermaid
flowchart LR
  G[GitHub batch push] --> J[Jenkins Freestyle job]
  J --> B[Private Kaggle batch dataset]
  B --> K[Kaggle: T4 x2 training]
  F[Food-101 images on Kaggle] --> K
  C[Private checkpoint dataset] --> K
  K --> A[Model and measured test accuracy]
  A --> Q{Better than live app?}
  Q -->|No| R[model rejected: keep app and image]
  Q -->|Yes| D[Build and test Docker image]
  D --> H[Public Docker Hub: latest and build tag]
  H --> V[FastAPI on AWS VM]
  V --> C
```

## Files

```text
config/FA23-BCS-119.json        Instructor's unchanged personal configuration
config/deployment.example.json Non-secret account/server settings template
split.py                      Unmodified Appendix A splitting code
data/                         Incoming batch CSVs (image IDs and labels only)
kaggle/train.py               Initial training, GPU benchmarks, retraining, evaluation
kaggle/kernel-metadata.json   Private script with Food-101, batches, and checkpoint sources
app/                          FastAPI endpoints, model validation, upload page
artifacts/                    Generated model.pt and metrics.json, excluded from Git
scripts/pipeline.py           Kaggle polling, artifact validation, gate, deployment
scripts/jenkins-build.sh      Jenkins Execute shell entrypoint
scripts/bootstrap-build.sh    Initial training entrypoint with a shared Kaggle lock
scripts/render_jenkins_jobs.py Generate disabled Freestyle job configurations
scripts/check_serving.py       CPU-only Kaggle test of the deployed API on 200 test images
scripts/capture_evidence.py    Capture genuine browser screenshots with provenance metadata
scripts/setup-ubuntu.sh       Fresh Ubuntu 24.04 server installation
scripts/configure.py          Write account settings without credentials
scripts/make_batch.py         Create practice data exclusively from train.txt
tests/                        Split, pipeline, batch safety, and inference tests
docs/SETUP.md                 Account and AWS setup sequence
docs/JENKINS.md               Required Freestyle job and credentials setup
report/REPORT_TEMPLATE.md     Five required report sections and evidence checklist
```

## Setup

Follow [docs/SETUP.md](docs/SETUP.md), then [docs/JENKINS.md](docs/JENKINS.md). Run configuration after creating a phone-verified Kaggle account and launching the VM:

```bash
python scripts/configure.py --kaggle-user syedhamadraza --github-user Hamad-Raza --docker-user hamadsyed848 --app-url http://YOUR_VM_PUBLIC_IP:8000
```

Credentials are supplied through Jenkins, never committed. Create the **public** Docker Hub repository `hamadsyed848/fa23-bcs-119-food101` before the first deployment.

## Splitting and training

Food-101 images remain on Kaggle. The pipeline uploads only config, the instructor's `split.py`, run settings, and the selected batch CSV into a private dataset. The Kaggle script executes:

```bash
python split.py config/FA23-BCS-119.json /path/to/food-101 .
```

It verifies 70,700 train IDs and 20,200 test IDs. The remaining 10,100 images are not used independently. During retraining, only explicitly provided batch rows may introduce reserved images. The CSV label column is authoritative; test IDs are always rejected.

Initial run: ImageNet-pretrained ResNet-50, 18 epochs, mixed precision and `DistributedDataParallel` (one process per T4, `distributed` setting) on two T4 GPUs; retraining uses `DataParallel` on the same two GPUs unless `distributed` is enabled in `config/deployment.json`. Before the full initial run, benchmark one complete training epoch on each GPU configuration from the same initial weights and with the same total batch size. Benchmark updates are discarded. The measured initial training duration includes the full training and final test evaluation; benchmark durations are recorded separately.

Later runs: load the last deployed checkpoint, train five epochs on the new batch plus a random sample of exactly 30,000 additional personal training images, then evaluate the unchanged full test split. The replay sample excludes batch IDs, preserving every supplied batch label and the required replay count.

Start the first full training/deployment from the configured server, with credentials available:

```bash
/opt/pdc-a2/venv/bin/python scripts/pipeline.py bootstrap
```

The bootstrap creates private datasets when absent, trains, downloads `train.txt` and `test.txt` into the repository, builds the Docker image, and deploys it. Bootstrap requires an empty checkpoint dataset; after successful deployment use normal batch runs. The initial model uses `trained_on_batch: "none"`. Save the generated split files in Git before grading begins.

After initial deployment Jenkins runs:

```bash
bash scripts/jenkins-build.sh
```

It identifies the CSV added/changed in the latest commit. Commits without a batch do nothing. One batch CSV per commit is supported.

## API

`GET /accuracy` returns exactly the six required fields: `accuracy` (0–1), `model_version`, `trained_on_batch`, `gpus`, `train_minutes`, and `student_id`. `gpus` and `train_minutes` always describe the first full training run.

`POST /predict` accepts multipart field `image`, returning `label` and `confidence` (0–1). `GET /` is the upload interface. `GET /health` is the container readiness endpoint.

```bash
curl http://YOUR_VM_PUBLIC_IP:8000/accuracy
curl -F image=@food.jpg http://YOUR_VM_PUBLIC_IP:8000/predict
```

The image contains the checkpoint and its own `metrics.json`; SHA-256 and checkpoint metadata checks prevent reporting metrics for another model. Inference uses the exact normalization, resize, crop, and class order saved by training.

## Deployment decisions and queue handling

Compare candidate accuracy against `/accuracy` from the live app (baseline zero only if unavailable). Strict improvement deploys; a tie or lower accuracy prints `model rejected` and changes neither the app, the checkpoint dataset, nor Docker Hub. An accepted model is container-tested before replacement. The checkpoint advances after the new app passes its readiness check. A failed replacement attempts to restore the previous container image.

The instructor's newer update overrides the PDF's 40-minute kernel timeout. Poll a **specific kernel version** while queued/running, for up to 43,200 seconds (12 hours). Temporary status-query failures are retried. Explicit Kaggle failure/error/cancellation fails the build. If no terminal status arrives within the allowance, exit 2 and configure Jenkins to mark it **UNSTABLE**, preserving the live model and distinguishing an unfinished run from a training failure. Configuration, artifact, or deployment errors remain genuine build failures.

The poller uses Kaggle's returned notebook URL, including any slug normalization. After submission it records the reference and expected artifact identity in `.runtime/pending-run.json`. A retry can run `python scripts/pipeline.py resume` to wait for and deploy the same submitted run without requesting another GPU run. The bootstrap wrapper detects this saved state automatically; a normal batch retry resumes only its own pending batch.

Initial `gpus`/`train_minutes` remain unchanged after retraining. `run_minutes` and GPU benchmark evidence stay in the full metrics file. Evidence copies are stored under `.runtime/evidence-build-*/` for Jenkins archiving.

## Local verification

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests use a temporary synthetic checkpoint for real inference and synthetic metadata for split validation. They do not produce a submission model or training results.

After deployment, the verification Freestyle job runs `scripts/check_serving.py`. Its separate CPU Kaggle notebook reads 200 IDs from the personal test split and sends the images directly to `/predict`. It records measured accuracy, the gap from `/accuracy`, API shape, initial GPU/time evidence, and model-version stability in `serving-check.json` and `prediction-check.csv`. Dataset images are not saved on EC2 or in Git.

The optional performance job runs `scripts/profile_training.py` on a separate two-T4 notebook. It compares the existing input pipeline against a decoded uint8 RAM cache, GPU normalization, channels-last memory layout and larger batches, using only personal training IDs and their true labels. Any projected full-run times are explicitly labeled estimates. This experiment does not publish a model or alter the live app, checkpoint, image tags or existing first-run timing evidence.

With `--train-candidate`, a measured configuration is eligible for an isolated fresh initial run only when the same total batch fits on both one and two GPUs and its estimated full duration has margin inside the grading range. The fresh run uses its own private batch/checkpoint datasets, trains all 70,700 personal training IDs for 18 epochs and evaluates all 20,200 test IDs. Its actual timer includes preparing the decoded cache, excludes the separate GPU benchmarks, and is never adjusted after measurement. Results are validated and archived without automatic production replacement. The standard pipeline leaves caching disabled unless `cache_images` is enabled in deployment settings after validation.

The `--ddp` experiment measures one GPU per process with `torchrun` and `DistributedDataParallel`. Decoded uint8 files are created in a temporary directory under `/kaggle/temp`, shared through memory maps, and removed on completion; they are never notebook outputs downloaded to Jenkins. The two ranks train disjoint sampler partitions and reduce evaluation counts across the exact 20,200 test IDs. Benchmark projections use measured throughput after startup warmup. A private tools dataset supplies the exact worker source. Enabling `distributed` in production settings includes that worker in every private batch version; the default serving API and checkpoint format remain the same.

After real artifacts exist, local serving is available with `.venv/Scripts/python.exe -m uvicorn app.main:app --port 8000`. Docker building requires a running Docker engine; the EC2 server provides one.

## Grading and submission

- Required initial accuracy: at least 0.70. Grader prediction accuracy on 200 test images: at least 0.65 and within 8 percentage points of reported accuracy.
- Evidence: initial run used two GPUs and took 30–90 measured minutes. Do not invent metrics or artificially change the timer to meet this range; adjust training choices after observing a genuine run.
- GitHub repository: `Hamad-Raza/pdc-a2-fa23-bcs-119`; invite `qasimalik@gmail.com` as a collaborator using GitHub's invitation flow.
- Docker Hub: public `hamadsyed848/fa23-bcs-119-food101`, with `latest` and `build-<number>` tags.
- Keep Jenkins and the web app running, and stop student pushes during the grading freeze until the instructor announces completion.
- Report: `FA23-BCS-119.pdf`, at most six pages, at least eight genuine screenshots. See the report template.
- Submission form provided by the instructor: https://forms.gle/n4GBNzmZHY3wXANq5
- Response sheet provided by the instructor: https://docs.google.com/spreadsheets/d/1uJ5VYrAShYkz3XfU9VbplmhnB7rB1Sw0GOCxqedxl3E/

## References checked during implementation

- [Kaggle kernel CLI and T4 x2 accelerator](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)
- [Kaggle dataset creation/versioning/status CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md)
- [Jenkins Linux installation](https://www.jenkins.io/doc/book/installing/linux/)
- [Jenkins shell unstable exit code support](https://javadoc.jenkins-ci.org/hudson/tasks/Shell.html)
- [PyTorch mixed precision and multiple GPU processes](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)
