# FA23-BCS-119 — PDC Assignment 2

SYED HAMAD RAZA TAQI. Export the finished report as **FA23-BCS-119.pdf**, no more than six pages. Replace every TODO with measured evidence. Include at least eight genuine screenshots; never include credentials.

## Architecture

Insert the whole-pipeline diagram from README. Describe the GitHub webhook, Jenkins VM, private Kaggle batch/checkpoint datasets, Food-101 image mount, two-GPU training, accuracy gate, public Docker Hub image, and FastAPI app.

Personal seed: `2091700138`. Split: 70,700 training IDs, 20,200 test IDs; 10,100 reserved for the instructor. Explain that only instructor-supplied batch rows introduce reserved IDs and test images never enter training.

**Screenshot 1:** Kaggle dataset attachments and T4 x2 selection/GPU log.

## Jenkins

Include the job URL and repository URL. Explain Freestyle SCM, push webhook, secret bindings, no concurrent builds, and the 12-hour queue allowance. Include the Execute shell wrapper and summarize the Python orchestration script.

**Screenshot 2:** SCM configuration. **Screenshot 3:** GitHub hook trigger and successful webhook delivery. **Screenshot 4:** shell build step and unstable exit-code setting. Keep all token values hidden.

## Dockerfile

Include the Dockerfile and kernel-metadata.json from the final repository. Explain CPU inference, bundled model/metrics, and the exact three Kaggle dataset sources.

**Screenshot 5:** Docker Hub public repository with `latest` and versioned tags. **Screenshot 6:** running app showing a prediction and the matching `/accuracy` response.

## Console log

Include the output of one complete batch build: batch detection, ready dataset, queued/running/complete states, downloaded artifacts, comparison, and exactly `model deployed` or `model rejected`. Describe why the measured accuracy led to this result.

**Screenshot 7:** successful initial training/evaluation metrics. **Screenshot 8:** complete batch build outcome. Add another screenshot if necessary to show the changed batch/version, or unchanged image on rejection.

| Measurement | Before batch | Candidate | Served after build |
| --- | --- | --- | --- |
| Test accuracy (fraction) | TODO | TODO | TODO |
| model_version | TODO | TODO | TODO |
| trained_on_batch | none | TODO | TODO |
| Docker image digest | TODO | TODO | TODO |

## Speedup

Use measured epoch times from the archived `metrics.json`; benchmark runs start with the same weights and use the same total batch size. Explain observed overhead if two GPUs do not deliver an ideal 2x speedup.

| Measurement | Measured value |
| --- | --- |
| Initial full training + test evaluation, minutes | TODO |
| Retraining + test evaluation, minutes | TODO |
| One-GPU epoch, seconds | TODO |
| Two-GPU epoch, seconds | TODO |
| GPU speedup: one-GPU time / two-GPU time | TODO |
| Initial-to-retrain time ratio | TODO |

`gpus` and `train_minutes` in the live API continue to describe the first full training. Retraining duration is recorded separately as `run_minutes`. Benchmark time is separate from initial full training time.
