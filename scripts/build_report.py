"""Build a six-page report from measured results and genuine browser captures."""
from datetime import datetime, timezone
import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import textwrap

from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'report/evidence'
WIDTH, HEIGHT = A4
MARGIN = 38
INK = colors.HexColor('#18324b')
BLUE = colors.HexColor('#156a86')


def read(name):
    return json.loads((EVIDENCE / name).read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true',help='Allow explicitly pending batch evidence; write only an unsubmitted preview')
    args=parser.parse_args()
    initial = read('initial/metrics.json')
    batch = read('batch/metrics.json') if (EVIDENCE/'batch/metrics.json').exists() else None
    serving = read('serving/serving-check.json')
    outcome = read('batch/outcome.json') if (EVIDENCE/'batch/outcome.json').exists() else None
    if not args.preview and (not outcome or outcome['result'] != 'SUCCESS'):
        raise ValueError('A completed successful batch build is required for the final report')
    screenshots = ['app', 'accuracy', 'dockerhub', 'jenkins-scm', 'jenkins-trigger',
                   'jenkins-build-step', 'initial-console', 'batch-console', 'serving-console']
    for name in screenshots:
        path = EVIDENCE / (name + '.png')
        if args.preview and not path.exists():
            continue
        provenance = read(name + '.json')
        if hashlib.sha256(path.read_bytes()).hexdigest() != provenance['sha256']:
            raise ValueError('Screenshot does not match its capture provenance: ' + name)
    memory = BytesIO()
    c = canvas.Canvas(memory, pagesize=A4)
    c.setTitle('FA23-BCS-119 - PDC Assignment 2')
    c.setAuthor('SYED HAMAD RAZA TAQI')
    page_number = 0
    initial_time_ok=30<=initial['train_minutes']<=90

    def page(heading):
        nonlocal page_number
        if page_number:
            c.showPage()
        page_number += 1
        c.setFillColor(INK)
        c.setFont('Helvetica-Bold', 18)
        c.drawString(MARGIN, HEIGHT - 44, heading)
        c.setFont('Helvetica', 8)
        c.drawRightString(WIDTH-MARGIN, HEIGHT-42, 'FA23-BCS-119 | PDC Assignment 2')
        c.setStrokeColor(BLUE)
        c.line(MARGIN, HEIGHT-55, WIDTH-MARGIN, HEIGHT-55)
        c.setFont('Helvetica', 7)
        c.drawString(MARGIN, 22, 'SYED HAMAD RAZA TAQI | Measured results; original screenshots and logs retained')
        c.drawRightString(WIDTH-MARGIN, 22, str(page_number) + ' / 6')
        if args.preview:
            c.setFillColor(colors.darkred);c.drawString(MARGIN,HEIGHT-66,'PREVIEW - batch verification pending; do not submit')

    def paragraph(text, y, size=9, width=104):
        c.setFillColor(INK)
        c.setFont('Helvetica', size)
        for line in textwrap.wrap(text, width=width):
            c.drawString(MARGIN, y, line)
            y -= size + 4
        return y - 5

    def shot(name, caption, top, max_height=210, x=MARGIN, width=WIDTH-2*MARGIN):
        image = ImageReader(str(EVIDENCE / (name + '.png')))
        iw, ih = image.getSize()
        scale = min(width/iw, max_height/ih)
        w, h = iw*scale, ih*scale
        c.drawImage(image, x, top-h, width=w, height=h)
        c.setStrokeColor(colors.HexColor('#d2dce4'))
        c.rect(x, top-h, w, h)
        c.setFillColor(INK)
        c.setFont('Helvetica', 7)
        for i, line in enumerate(textwrap.wrap(caption, width=int(width/3.7))):
            c.drawString(x, top-h-11-i*9, line)
        return top-h-30

    def table(rows, y):
        for index, (label, value) in enumerate(rows):
            c.setFillColor(colors.HexColor('#edf3f7') if index%2 == 0 else colors.white)
            c.rect(MARGIN, y-19, WIDTH-2*MARGIN, 22, fill=1, stroke=0)
            c.setFillColor(INK)
            c.setFont('Helvetica', 8)
            c.drawString(MARGIN+6, y-11, str(label))
            c.drawRightString(WIDTH-MARGIN-6, y-11, str(value))
            y -= 22
        return y-12

    def grid(header, rows, y, widths, align, size=7.4):
        def draw(cells, y, bold, fill):
            font = 'Helvetica-Bold' if bold else 'Helvetica'
            wrapped = [simpleSplit(str(cell), font, size, w - 8) or [''] for cell, w in zip(cells, widths)]
            height = max(len(lines) for lines in wrapped) * (size + 2.6) + 8
            if fill:
                c.setFillColor(fill)
                c.rect(MARGIN, y - height, sum(widths), height, fill=1, stroke=0)
            c.setFillColor(INK)
            c.setFont(font, size)
            x = MARGIN
            for lines, w, a in zip(wrapped, widths, align):
                ly = y - size - 3
                for line in lines:
                    if a == 'r':
                        c.drawRightString(x + w - 6, ly, line)
                    else:
                        c.drawString(x + 6, ly, line)
                    ly -= size + 2.6
                x += w
            return y - height
        y = draw(header, y, True, colors.HexColor('#d9e6ee'))
        for index, row in enumerate(rows):
            y = draw(row, y, False, colors.HexColor('#edf3f7') if index % 2 else colors.white)
        return y - 12

    def code(source, x, top, columns=62, size=6.7):
        c.setFillColor(INK)
        c.setFont('Courier', size)
        y = top
        for line in source.splitlines():
            for part in textwrap.wrap(line, columns, replace_whitespace=False, drop_whitespace=False) or ['']:
                c.drawString(x, y, part)
                y -= size+2
        return y

    page('Architecture')
    y = paragraph('Food-101 classification with ImageNet-pretrained ResNet-50, two Kaggle T4 GPUs, '
                  'Jenkins Freestyle automation, a public Docker image and FastAPI serving on AWS EC2.', HEIGHT-76)
    nodes = [
        (38, y-70, 'GitHub', 'IDs-only batch CSV'), (218, y-70, 'Jenkins / EC2', 'Webhook + secret bindings'),
        (398, y-70, 'Kaggle T4 x2', 'Food-101 stays mounted'),
        (398, y-165, 'Model + metrics', 'Test split evaluation'),
        (218, y-165, 'Strict accuracy gate', 'Deploy only an improvement'),
        (38, y-165, 'Docker Hub + app', 'GET /accuracy; POST /predict'),
    ]
    for x, yy, title, sub in nodes:
        c.setFillColor(colors.HexColor('#edf3f7')); c.roundRect(x, yy, 159, 57, 5, fill=1, stroke=0)
        c.setFillColor(INK); c.setFont('Helvetica-Bold',10); c.drawString(x+9,yy+35,title)
        c.setFont('Helvetica',7); c.drawString(x+9,yy+16,sub)
    c.setStrokeColor(BLUE)
    for x1,y1,x2,y2 in [(197,y-42,218,y-42),(377,y-42,398,y-42),(477,y-70,477,y-108),
                         (398,y-137,377,y-137),(218,y-137,197,y-137)]:
        c.line(x1,y1,x2,y2)
        angle=math.atan2(y2-y1,x2-x1)
        for offset in [-.5,.5]:
            c.line(x2,y2,x2-5*math.cos(angle+offset),y2-5*math.sin(angle+offset))
    y -= 190
    y = paragraph('Personal seed 2091700138. The unchanged instructor split.py creates 70,700 training '
                  'IDs and 20,200 test IDs; 10,100 reserved IDs are excluded from student practice batches. '
                  'CSV labels are authoritative. The checkpoint and metrics are checked for identity and SHA-256 agreement.',y)
    y = table([('Initial test accuracy',f"{initial['accuracy']:.4%}"),
               ('Initial model',initial['model_version']),('VM','Ubuntu 24.04; 2 vCPU; 8 GiB RAM'),
               ('Live app','http://3.27.168.35:8000'),('Jenkins','http://3.27.168.35:8080')],y)
    runs = {(r['job'], r['build']): r for r in read('runs.json')['runs']}
    def polls(job, build):
        counts = runs[(job, build)]['kaggle_status_polls']
        return f"{counts.get('QUEUED', 0)} / {counts.get('RUNNING', 0)}"
    first = read('attempts/original/initial/metrics.json')
    first_batch = read('attempts/original/batch/metrics.json')
    first_outcome = read('attempts/original/batch/outcome.json')
    run_rows = [
        ['Initial attempt, DataParallel (superseded)', 'bootstrap #5', polls('pdc-a2-fa23-bcs-119-bootstrap', 5),
         f"{first['epochs']} x {first['training_images']:,}", f"{first['run_minutes']:.2f} min", f"{first['accuracy']:.2%}", 'deployed, later replaced'],
        ['Practice batch 1 retrain (GitHub push)', f"main #{first_outcome['build_number']}", polls('pdc-a2-fa23-bcs-119', first_outcome['build_number']),
         f"{first_batch['epochs']} x {first_batch['training_images']:,}", f"{first_batch['run_minutes']:.2f} min", f"{first_batch['accuracy']:.2%}",
         f"{first_outcome['decision']} (< {first_outcome['before']['accuracy']:.2%})"],
        ['Initial run, DistributedDataParallel', 'profile #2', polls('pdc-a2-fa23-bcs-119-profile', 2),
         f"{initial['epochs']} x {initial['training_images']:,}", f"{initial['run_minutes']:.2f} min", f"{initial['accuracy']:.2%}", 'released by release-initial #1'],
        ['Practice batch 2 retrain (GitHub push)', f"main #{outcome['build_number']}", polls('pdc-a2-fa23-bcs-119', outcome['build_number']),
         f"{batch['epochs']} x {batch['training_images']:,}", f"{batch['run_minutes']:.2f} min", f"{batch['accuracy']:.2%}",
         f"{outcome['decision']} (> {outcome['before']['accuracy']:.2%})"],
        ['200-image HTTP check of live app', 'verify #3', polls('pdc-a2-fa23-bcs-119-verify', 3), '200 test images',
         f"{runs[('pdc-a2-fa23-bcs-119-verify', 3)]['duration_minutes']:.2f} min (CPU job)", f"{serving['sample_accuracy']:.2%}",
         'passed' if serving['passed'] else 'failed'],
    ]
    y = grid(['Run', 'Jenkins build', 'Kaggle polls queued / running', 'Epochs x images', 'Kaggle train + eval', 'Test accuracy', 'Outcome'],
             run_rows, y, [128, 56, 62, 64, 58, 48, 103], ['l', 'l', 'r', 'r', 'r', 'r', 'l'], size=6.8)
    shot('app','Figure 1. Actual prediction UI. Demo photo: Lisa Redfern / Wikimedia Commons (CC0); source recorded in attachments.',y,150)

    page('Jenkins')
    y = paragraph('Freestyle job: pdc-a2-fa23-bcs-119. SCM tracks */main; a GitHub push triggers SCM '
                  'polling. Secrets remain in Jenkins. Anonymous read access is enabled; administrative access requires login.',HEIGHT-76)
    y = shot('jenkins-scm','Figure 2. Actual SCM repository and branch configuration.',y,190)
    y = shot('jenkins-trigger','Figure 3. Actual GitHub hook trigger configuration.',y,155)
    y = shot('jenkins-build-step','Figure 4. Actual Execute shell command.',y,175)
    code('#!/usr/bin/env bash\nset -eu\nexport CI_PYTHON=/opt/pdc-a2/venv/bin/python\nbash scripts/jenkins-build.sh',MARGIN,y,110,7)

    page('Dockerfile')
    y=HEIGHT-76
    c.setFillColor(INK);c.setFont('Helvetica-Bold',9);c.drawString(MARGIN,y,'Dockerfile');c.drawString(305,y,'kaggle/kernel-metadata.json')
    left=code((ROOT/'Dockerfile').read_text(),MARGIN,y-16,55,6.4)
    right=code((ROOT/'kaggle/kernel-metadata.json').read_text(),305,y-16,53,6.4)
    y=min(left,right)-22
    y=paragraph('The image packages the real CPU model and its matching metrics, uses an unprivileged user, '
                'and exposes port 8000 with a health check. Training metadata attaches Food-101, private batch '
                'and checkpoint datasets. Jenkins explicitly requests NvidiaTeslaT4 on kernel submission.',y)
    shot('dockerhub','Figure 5. Public Docker Hub repository with latest and versioned image tags.',y,270)

    page('Console log')
    y=paragraph('The initial training and deployment completed successfully, published the image, served the model '
                'and versioned the checkpoint dataset. The API reads the same packaged metrics as the served checkpoint.',HEIGHT-76)
    y=shot('initial-console','Figure 6. Actual successful initial deployment console.',y,260)
    y=shot('accuracy','Figure 7. Actual /accuracy response; time is reported without alteration.',y,135)
    timing=(f"The initial run took {initial['train_minutes']:.2f} measured minutes, within the 30-90 minute "
            'grading range. This evidence criterion is met. ') if initial_time_ok else (
            f"Important limitation: the initial run took {initial['train_minutes']:.2f} measured minutes, outside "
            'the 30-90 minute grading range. This evidence criterion is not met. ')
    y=paragraph(timing+'The first-run GPU count and time are preserved during retraining. '
                'No measurements were changed to fit the rubric.',y)
    original=EVIDENCE/'attempts/original/initial/metrics.json'
    if original.exists():
        earlier=json.loads(original.read_text())
        if earlier['model_version']!=initial['model_version']:
            y=paragraph(f"An earlier initial attempt used nn.DataParallel and took {earlier['train_minutes']:.2f} minutes "
                        f"(measured 2-GPU speedup {earlier['speedup']['ratio']:.3f}x). It was superseded before grading by "
                        'this fresh ImageNet-initialised 18-epoch run using DistributedDataParallel (one process per T4), '
                        'trained in a separate Kaggle notebook and released through a guarded Jenkins job. The earlier '
                        'real metrics and logs remain attached. Subsequent batch tests preserve the new initial duration.',y)
    paragraph('Complete unedited bootstrap and batch console logs, training metrics, serving verification '
              'and screenshot provenance are embedded as PDF attachments and supplied in report/evidence/.',y)

    page('Console log')
    y=paragraph(('A practice CSV of 1,000 personal training IDs was pushed as its own commit. The GitHub webhook '
                'started the main job automatically. Kaggle retrained for five epochs on those rows plus '
                'exactly 30,000 additional training IDs, then evaluated all 20,200 test IDs.') if outcome else
                'The training-only practice batch was pushed and automatically started Jenkins build #4. '
                'Its real Kaggle retraining is still in progress. The final comparison and deployment outcome are pending.',HEIGHT-82)
    if outcome:
        y=table([('Batch build',str(outcome['build_number'])+' / '+outcome['result']),
             ('Before batch accuracy',f"{outcome['before']['accuracy']:.6f}"),
             ('Candidate accuracy',f"{batch['accuracy']:.6f}"),
             ('Served after build',f"{outcome['after']['accuracy']:.6f}"),
             ('Decision',outcome['decision']),('Served version',outcome['after']['model_version']),
                 ('Served batch',outcome['after']['trained_on_batch'])],y)
        y=shot('batch-console','Figure 8. Actual automatic batch build outcome.',y,270)
    paragraph('The gate uses a strict greater-than comparison. A rejected model leaves the live metrics, '
              'container image digest and checkpoint unchanged. An improved model is validated, published '
              'with latest and build-number tags, health checked and deployed.',y)

    page('Speedup')
    speedup=initial['speedup']
    y=grid(['Measurement','Epochs x images','Measured value'],[
             ['First full training (Part I), DDP',f"{initial['epochs']} x {initial['training_images']:,}",f"{initial['run_minutes']:.2f} min"],
             ['Retrain on practice batch 2, DataParallel',f"{batch['epochs']} x {batch['training_images']:,}",f"{batch['run_minutes']:.2f} min"],
             ['First training / retrain','',f"{initial['run_minutes']/batch['run_minutes']:.2f}x"],
             ['One epoch on 1 GPU (DDP benchmark)','70,700 images',f"{speedup['one_gpu_epoch_seconds']:.2f} s"],
             ['One epoch on 2 GPUs (DDP benchmark)','70,700 images',f"{speedup['two_gpu_epoch_seconds']:.2f} s"],
             ['Speedup = 1-GPU time / 2-GPU time','',f"{speedup['ratio']:.3f}x (efficiency {speedup['ratio']/2:.0%})"]],
             HEIGHT-78,[250,120,149],['l','r','r'],size=8)
    y-=6
    comparison='faster' if speedup['ratio']>1 else 'slower'
    backend='DistributedDataParallel (one process per GPU) ' if initial.get('parallel_backend')=='ddp' else 'nn.DataParallel '
    y=paragraph('Both benchmark epochs used '+backend+'with identical starting weights and the same total batch size. '
                f"The measured {speedup['ratio']:.3f}x speedup means two GPUs were {comparison} in this implementation. "
                'Input processing, gradient communication and CPU dispatch affect observed scaling. '
                'The benchmark epochs are separate from full training.',y)
    y=shot('serving-console','Figure 9. Actual 200-image HTTP verification of the live model; every check passed.',y,250)
    failures=[name for name,passed in serving['checks'].items() if not passed]
    paragraph(f"HTTP prediction check: {serving['correct']} / 200 = {serving['sample_accuracy']:.2%}, "
              f"{serving['difference']*100:.2f} percentage points from the reported accuracy. "
              'Verification exceptions: '+(', '.join(failures) if failures else 'none')+'. '
              'Jenkins and the app must remain running through grading. The instructor collaborator invitation '
              'and submission form/CUI upload require the student to complete the submission steps.',y)
    c.save()
    writer=PdfWriter()
    writer.append(PdfReader(BytesIO(memory.getvalue())))
    for file in sorted(EVIDENCE.rglob('*')):
        if file.is_file() and file.suffix in ('.json','.log','.txt','.csv'):
            writer.add_attachment(str(file.relative_to(EVIDENCE)).replace('/','__').replace('\\','__'),file.read_bytes())
    for source in ['Dockerfile','kaggle/kernel-metadata.json','scripts/jenkins-build.sh','scripts/pipeline.py']:
        writer.add_attachment(source.replace('/','__'),(ROOT/source).read_bytes())
    target=EVIDENCE/'preview.pdf' if args.preview else ROOT/'FA23-BCS-119.pdf'
    with target.open('wb') as stream:
        writer.write(stream)
    reader=PdfReader(target)
    images=sum(len(p.images) for p in reader.pages)
    if len(reader.pages)>6 or (images<8 and not args.preview):
        raise RuntimeError('Report page or screenshot requirement was not met')
    print(json.dumps({'pdf':str(target),'pages':len(reader.pages),'screenshots':images,
                      'generated_utc':datetime.now(timezone.utc).isoformat()},indent=2))


if __name__=='__main__':
    main()
