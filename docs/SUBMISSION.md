# Submission details

Use these values in the [instructor's form](https://forms.gle/n4GBNzmZHY3wXANq5). The form has been inspected; no response has been submitted.

| Form field | Value |
| --- | --- |
| Full Name | SYED HAMAD RAZA TAQI |
| Registration Number | FA23-BCS-119 |
| Web app URL | http://3.27.168.35:8000 |
| Github Repo URL | https://github.com/Hamad-Raza/pdc-a2-fa23-bcs-119 |
| Jenkins Job URL | http://3.27.168.35:8080/job/pdc-a2-fa23-bcs-119/ |
| Docker Hub Image Name | hamadsyed848/fa23-bcs-119-food101 |

Before submitting:

- Review the final `FA23-BCS-119.pdf` and actual live results. `report/evidence/preview.pdf` is an explicitly unfinished preview and must not be submitted.
- In [repository access settings](https://github.com/Hamad-Raza/pdc-a2-fa23-bcs-119/settings/access), invite `qasimalik@gmail.com` with permission to push the grading batch. An invitation has not been sent automatically.
- Complete the instructor's form, then verify your own response using the response-sheet link in the assignment.
- Upload `FA23-BCS-119.pdf` to the CUI portal.
- Leave the EC2 instance, Jenkins service and web-app container running until the instructor announces grading is over. Keep the instance IP and both public URLs stable.
- Stop student GitHub pushes when grading begins. The instructor's batch pushes must still trigger the enabled main Jenkins job.

The instructor's later update replaces the PDF's short Kaggle wait: allow up to 12 hours while a run is queued or running. It does not remove the separate 30–90-minute evidence criterion for the measured first full training. Retraining preserves the accepted initial model's `gpus` and `train_minutes`.

Jenkins Credentials contains the tokens. Do not add them, the SSH key, Food-101 images or model weights to Git. The public Docker image includes the matching model and metrics; datasets remain mounted on Kaggle.

Report tooling downloads complete real console logs and checks the measured deployment decision against the live API and Docker digest. The final report includes the required five headings, no more than six pages, at least eight genuine screenshots, and full evidence as attachments. A final PDF is generated only after a successful automatic batch test.
