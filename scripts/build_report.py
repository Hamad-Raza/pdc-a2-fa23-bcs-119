"""Build a six-page report from measured results and genuine browser captures."""
from datetime import datetime, timezone
import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re

from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'report/evidence'
WIDTH, HEIGHT = A4
MARGIN = 38
CONTENT = WIDTH - 2 * MARGIN
INK = colors.HexColor('#18324b')
MUTED = colors.HexColor('#5b6b7a')
BLUE = colors.HexColor('#156a86')
RULE = colors.HexColor('#d2dce4')
ZEBRA = colors.HexColor('#edf3f7')
CODE_BG = colors.HexColor('#f4f6f8')
# Validated categorical slots 1 and 2 (dataviz reference palette, light mode).
SERIES_1 = colors.HexColor('#257de0')
SERIES_2 = colors.HexColor('#f47230')


def read(name):
    return json.loads((EVIDENCE / name).read_text())


def log_lines(path):
    """Kaggle logs are a JSON list of stream records; return the plain stdout lines."""
    raw = Path(path).read_text(encoding='utf-8')
    try:
        text = ''.join(entry['data'] for entry in json.loads(raw))
    except ValueError:
        text = raw
    return text.splitlines()


def epochs(lines, phase):
    pattern = re.compile(phase + r' epoch=(\d+)/(\d+) gpus=(\d+) seconds=([\d.]+) loss=([\d.]+) train_accuracy=([\d.]+)')
    rows = []
    for line in lines:
        found = pattern.search(line)
        if found:
            rows.append({'epoch': int(found.group(1)), 'seconds': float(found.group(4)),
                         'loss': float(found.group(5)), 'train_accuracy': float(found.group(6))})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', action='store_true', help='Allow explicitly pending batch evidence; write only an unsubmitted preview')
    args = parser.parse_args()
    initial = read('initial/metrics.json')
    batch = read('batch/metrics.json') if (EVIDENCE / 'batch/metrics.json').exists() else None
    serving = read('serving/serving-check.json')
    outcome = read('batch/outcome.json') if (EVIDENCE / 'batch/outcome.json').exists() else None
    if not args.preview and (not outcome or outcome['result'] != 'SUCCESS' or not batch):
        raise ValueError('A completed successful batch build is required for the final report')
    original = EVIDENCE / 'attempts/original'
    earlier = json.loads((original / 'initial/metrics.json').read_text()) if (original / 'initial/metrics.json').exists() else None
    earlier_batch = json.loads((original / 'batch/metrics.json').read_text()) if (original / 'batch/metrics.json').exists() else None
    earlier_outcome = json.loads((original / 'batch/outcome.json').read_text()) if (original / 'batch/outcome.json').exists() else None
    runs = {(r['job'], r['build']): r for r in read('runs.json')['runs']} if (EVIDENCE / 'runs.json').exists() else {}
    initial_log = log_lines(next((EVIDENCE / 'initial').glob('*training.log')))
    initial_epochs = epochs(initial_log, 'initial')
    batch_log = log_lines(EVIDENCE / 'batch/fa23-bcs-119-food-101-training.log') if batch else []
    batch_epochs = epochs(batch_log, 'retrain')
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
    figure = [0]

    def page(heading, subtitle=''):
        nonlocal page_number
        if page_number:
            c.showPage()
        page_number += 1
        c.setFillColor(INK)
        c.setFont('Helvetica-Bold', 18)
        c.drawString(MARGIN, HEIGHT - 44, heading)
        if subtitle:
            c.setFont('Helvetica', 10)
            c.setFillColor(MUTED)
            c.drawString(MARGIN + c.stringWidth(heading, 'Helvetica-Bold', 18) + 10, HEIGHT - 44, subtitle)
        c.setFillColor(INK)
        c.setFont('Helvetica', 8)
        c.drawRightString(WIDTH - MARGIN, HEIGHT - 42, 'FA23-BCS-119 | PDC Assignment 2')
        c.setStrokeColor(BLUE)
        c.line(MARGIN, HEIGHT - 55, WIDTH - MARGIN, HEIGHT - 55)
        c.setFont('Helvetica', 7)
        c.drawString(MARGIN, 22, 'SYED HAMAD RAZA TAQI | All values measured; screenshots, logs and metrics are attached to this PDF')
        c.drawRightString(WIDTH - MARGIN, 22, str(page_number) + ' / 6')
        if args.preview:
            c.setFillColor(colors.darkred)
            c.drawString(MARGIN, HEIGHT - 66, 'PREVIEW - batch verification pending; do not submit')
        return HEIGHT - 72

    def paragraph(text, y, size=8.6, x=MARGIN, width=CONTENT, font='Helvetica', color=INK):
        c.setFillColor(color)
        c.setFont(font, size)
        for line in simpleSplit(text, font, size, width):
            c.drawString(x, y, line)
            y -= size + 3.2
        return y - 4

    def subhead(text, y, x=MARGIN):
        c.setFillColor(BLUE)
        c.setFont('Helvetica-Bold', 9.5)
        c.drawString(x, y, text)
        return y - 13

    def table(header, rows, y, widths, x=MARGIN, size=7.2, align=None):
        align = align or ['l'] * len(widths)
        total = sum(widths)

        def draw_row(cells, y, bold=False, fill=None):
            font = 'Helvetica-Bold' if bold else 'Helvetica'
            def fit(text, w):
                out = []
                for line in simpleSplit(str(text), font, size, w - 8) or ['']:
                    while c.stringWidth(line, font, size) > w - 8 and len(line) > 1:
                        cut = len(line)
                        while cut > 1 and c.stringWidth(line[:cut], font, size) > w - 8:
                            cut -= 1
                        out.append(line[:cut])
                        line = line[cut:]
                    out.append(line)
                return out
            wrapped = [fit(cell, w) for cell, w in zip(cells, widths)]
            height = max(len(lines) for lines in wrapped) * (size + 2.4) + 6
            if fill:
                c.setFillColor(fill)
                c.rect(x, y - height, total, height, fill=1, stroke=0)
            c.setFillColor(INK)
            c.setFont(font, size)
            cx = x
            for lines, w, a in zip(wrapped, widths, align):
                ly = y - size - 2.5
                for line in lines:
                    if a == 'r':
                        c.drawRightString(cx + w - 4, ly, line)
                    else:
                        c.drawString(cx + 4, ly, line)
                    ly -= size + 2.4
                cx += w
            return y - height

        if header:
            y = draw_row(header, y, bold=True, fill=colors.HexColor('#d9e6ee'))
        for index, row in enumerate(rows):
            y = draw_row(row, y, fill=ZEBRA if index % 2 == 0 else None)
        c.setStrokeColor(RULE)
        c.line(x, y, x + total, y)
        return y - 10

    def shot(name, caption, top, max_height, x=MARGIN, width=CONTENT, crop=None):
        figure[0] += 1
        if crop:
            from PIL import Image
            image = ImageReader(Image.open(EVIDENCE / (name + '.png')).convert('RGB').crop(crop))
        else:
            image = ImageReader(str(EVIDENCE / (name + '.png')))
        iw, ih = image.getSize()
        scale = min(width / iw, max_height / ih)
        w, h = iw * scale, ih * scale
        c.drawImage(image, x, top - h, width=w, height=h)
        c.setStrokeColor(RULE)
        c.rect(x, top - h, w, h)
        y = top - h - 9
        c.setFillColor(MUTED)
        c.setFont('Helvetica', 6.8)
        for line in simpleSplit(f'Figure {figure[0]}. {caption}', 'Helvetica', 6.8, max(w, 150)):
            c.drawString(x, y, line)
            y -= 8.5
        return y - 6

    def code(source, x, top, width, size=6.3, title=None):
        lines = []
        for raw in source.splitlines():
            indent = len(raw) - len(raw.lstrip(' '))
            pad = ' ' * indent
            parts = simpleSplit(raw.strip(), 'Courier', size, width - 10 - c.stringWidth(pad, 'Courier', size)) if raw.strip() else ['']
            lines.extend([pad + parts[0]] + [pad + '  ' + part for part in parts[1:]])
        height = len(lines) * (size + 1.9) + 8 + (12 if title else 0)
        c.setFillColor(CODE_BG)
        c.setStrokeColor(RULE)
        c.roundRect(x, top - height, width, height, 3, fill=1, stroke=1)
        y = top - 9
        if title:
            c.setFillColor(BLUE)
            c.setFont('Helvetica-Bold', 7.2)
            c.drawString(x + 5, y, title)
            y -= 12
        c.setFillColor(INK)
        c.setFont('Courier', size)
        for line in lines:
            c.drawString(x + 5, y, line)
            y -= size + 1.9
        return top - height - 8

    def hbar_chart(title, rows, x, top, width, unit, legend=None, reference=None, value_format='{:.0f}'):
        """Horizontal bars from one baseline; rows: (label, value, color). Values labelled at bar ends."""
        figure[0] += 1
        label_w, bar_h, gap = 112, 11, 7
        y = top
        c.setFillColor(INK)
        c.setFont('Helvetica-Bold', 7.6)
        c.drawString(x, y, f'Figure {figure[0]}. {title}')
        y -= 8
        if legend:
            lx = x
            for name, color in legend:
                c.setFillColor(color)
                c.roundRect(lx, y - 7, 8, 8, 2, fill=1, stroke=0)
                c.setFillColor(INK)
                c.setFont('Helvetica', 6.8)
                c.drawString(lx + 11, y - 6, name)
                lx += 16 + c.stringWidth(name, 'Helvetica', 6.8) + 10
            y -= 12
        y -= 4
        plot_x, plot_w = x + label_w, width - label_w - 40
        top_of_bars = y
        maximum = max(v for _, v, _ in rows)
        if reference:
            maximum = max(maximum, reference[1])
        scale = plot_w / maximum
        if reference:
            bottom_of_bars = y - len(rows) * (bar_h + gap) + gap
            for value in reference[:2]:
                rx = plot_x + value * scale
                c.setDash(2, 2)
                c.setStrokeColor(colors.HexColor('#8a99a6'))
                c.line(rx, top_of_bars + 2, rx, bottom_of_bars - 2)
                c.setDash()
        for label, value, color in rows:
            c.setFillColor(INK)
            c.setFont('Helvetica', 6.8)
            c.drawRightString(plot_x - 5, y - bar_h + 2.5, label)
            length = max(value * scale, 1)
            c.setFillColor(color)
            c.rect(plot_x, y - bar_h, max(length - 3, 0.5), bar_h, fill=1, stroke=0)
            c.roundRect(plot_x + max(length - 6, 0), y - bar_h, min(6, length), bar_h, 3, fill=1, stroke=0)
            text = value_format.format(value) + ' ' + unit
            c.setFillColor(colors.white)
            c.rect(plot_x + length + 2, y - bar_h, c.stringWidth(text, 'Helvetica-Bold', 6.8) + 4, bar_h, fill=1, stroke=0)
            c.setFillColor(INK)
            c.setFont('Helvetica-Bold', 6.8)
            c.drawString(plot_x + length + 4, y - bar_h + 2.5, text)
            y -= bar_h + gap
        c.setStrokeColor(MUTED)
        c.setLineWidth(0.6)
        c.line(plot_x, top_of_bars + 2, plot_x, y + gap - 2)
        if reference:
            c.setFillColor(MUTED)
            c.setFont('Helvetica', 6.3)
            c.drawCentredString(plot_x + (reference[0] + reference[1]) / 2 * scale, y + gap - 9, reference[2])
            y -= 6
        c.setLineWidth(1)
        return y - 4

    def line_chart(title, points, x, top, width, height, y_range, reference=None):
        """One series (train accuracy per epoch); a dashed reference line for the test result."""
        figure[0] += 1
        c.setFillColor(INK)
        c.setFont('Helvetica-Bold', 7.6)
        c.drawString(x, top, f'Figure {figure[0]}. {title}')
        left, bottom = x + 26, top - height - 12
        plot_w, plot_h = width - 70, height - 14
        low, high = y_range
        px = lambda i: left + (i - 1) / (len(points) - 1) * plot_w
        py = lambda v: bottom + (v - low) / (high - low) * plot_h
        c.setFont('Helvetica', 6.3)
        for tick in [low + k * (high - low) / 5 for k in range(6)]:
            c.setStrokeColor(colors.HexColor('#e3e9ee'))
            c.setLineWidth(0.5)
            c.line(left, py(tick), left + plot_w, py(tick))
            c.setFillColor(MUTED)
            c.drawRightString(left - 3, py(tick) - 2, f'{tick:.0%}')
        for i in range(1, len(points) + 1):
            if i == 1 or i % 3 == 0:
                c.drawCentredString(px(i), bottom - 9, str(i))
        c.drawCentredString(left + plot_w / 2, bottom - 18, 'epoch')
        if reference:
            c.setDash(3, 2)
            c.setStrokeColor(SERIES_2)
            c.setLineWidth(1.2)
            c.line(left, py(reference[0]), left + plot_w, py(reference[0]))
            c.setDash()
            c.setFillColor(INK)
            c.setFont('Helvetica', 6.5)
            c.drawString(left + plot_w + 4, py(reference[0]) - 2, reference[1])
        c.setStrokeColor(SERIES_1)
        c.setLineWidth(2)
        path = c.beginPath()
        for i, value in enumerate(points, 1):
            (path.moveTo if i == 1 else path.lineTo)(px(i), py(value))
        c.drawPath(path, stroke=1, fill=0)
        for i, value in enumerate(points, 1):
            if i in (1, len(points)):
                c.setFillColor(colors.white)
                c.circle(px(i), py(value), 3.2, fill=1, stroke=0)
                c.setFillColor(SERIES_1)
                c.circle(px(i), py(value), 2.4, fill=1, stroke=0)
        c.setFillColor(INK)
        c.setFont('Helvetica', 6.5)
        c.drawString(left + plot_w + 4, py(points[-1]) - 2, f'train {points[-1]:.1%}')
        c.drawString(px(1) + 5, py(points[0]) - 3, f'{points[0]:.1%}')
        c.setLineWidth(1)
        return bottom - 26

    def minutes(value):
        return f'{value:.2f} min'

    def short(digest):
        return digest.split(':')[-1][:12]

    # ------------------------------------------------------------------ page 1
    y = page('Architecture', 'whole pipeline and every run')
    y = paragraph('A Food-101 classifier (ImageNet-pretrained ResNet-50, 101 classes) is fine-tuned on two Kaggle T4 GPUs, '
                  'served by FastAPI from a public Docker image on AWS EC2, and retrained automatically by a Jenkins '
                  'Freestyle job whenever a data batch is pushed to GitHub. Food-101 images never leave Kaggle; Git, '
                  'Jenkins and the Docker image only carry image IDs, code, the model and its metrics.', y)
    y -= 2
    node_w, node_h = 150, 44
    cols = [MARGIN, MARGIN + 184, MARGIN + 369]
    row1, row2 = y - node_h, y - node_h - 70
    nodes = [
        (cols[0], row1, '1  GitHub repo', 'push data/batch_NN.csv (IDs + labels)'),
        (cols[1], row1, '2  Jenkins on EC2', 'webhook > shell > scripts/pipeline.py'),
        (cols[2], row1, '3  Kaggle, GPU T4 x2', 'kaggle/train.py on Food-101 mount'),
        (cols[2], row2, '4  model.pt + metrics.json', 'top-1 accuracy on 20,200 test IDs'),
        (cols[1], row2, '5  Accuracy gate', 'new > live /accuracy ? deploy : reject'),
        (cols[0], row2, '6  Docker Hub + EC2 app', ':latest + :build-N, port 8000'),
    ]
    for nx, ny, title, sub in nodes:
        c.setFillColor(ZEBRA)
        c.roundRect(nx, ny, node_w, node_h, 5, fill=1, stroke=0)
        c.setFillColor(INK)
        c.setFont('Helvetica-Bold', 8.6)
        c.drawString(nx + 8, ny + 27, title)
        c.setFont('Helvetica', 6.6)
        c.drawString(nx + 8, ny + 11, sub)
    c.setStrokeColor(BLUE)
    arrows = [(cols[0] + node_w, row1 + 22, cols[1], row1 + 22), (cols[1] + node_w, row1 + 22, cols[2], row1 + 22),
              (cols[2] + 75, row1, cols[2] + 75, row2 + node_h), (cols[2], row2 + 22, cols[1] + node_w, row2 + 22),
              (cols[1], row2 + 22, cols[0] + node_w, row2 + 22)]
    for x1, y1, x2, y2 in arrows:
        c.line(x1, y1, x2, y2)
        angle = math.atan2(y2 - y1, x2 - x1)
        for offset in (-.5, .5):
            c.line(x2, y2, x2 - 5 * math.cos(angle + offset), y2 - 5 * math.sin(angle + offset))
    c.setFillColor(MUTED)
    c.setFont('Helvetica', 6.5)
    c.drawString(cols[2] + 80, row2 + node_h + 12, 'kaggle kernels output')
    for gx, gy, label in ((cols[0] + node_w, row1, 'webhook'), (cols[1] + node_w, row1, 'push'),
                          (cols[1] + node_w, row2, 'compare'), (cols[0] + node_w, row2, 'deploy')):
        c.drawCentredString(gx + (cols[1] - cols[0] - node_w) / 2, gy + 27, label)
    y = row2 - 16
    y = paragraph('Personal seed 2091700138: the unchanged instructor split.py gives 70,700 training IDs and 20,200 test IDs '
                  '(10,100 reserved IDs are never used by me). Private Kaggle datasets hold the batch files and the '
                  'current checkpoint; the checkpoint SHA-256 must match metrics.json before it is served or retrained.', y, size=8.2)
    y = subhead('Every run in this project', y)

    def run_info(job, build):
        return runs.get((job, build), {})

    def polls(job, build):
        counts = run_info(job, build).get('kaggle_status_polls', {})
        return f"{counts.get('QUEUED', 0)} / {counts.get('RUNNING', 0)}" if counts else '-'

    rows = []
    if earlier:
        rows.append(['Initial attempt, DataParallel (superseded)', 'bootstrap #5', polls('pdc-a2-fa23-bcs-119-bootstrap', 5),
                     f"{earlier['epochs']} x 70,700", minutes(earlier['run_minutes']), f"{earlier['accuracy']:.2%}", 'deployed, later replaced'])
    if earlier_batch and earlier_outcome:
        rows.append(['Practice batch 1 retrain (GitHub push)', f"main #{earlier_outcome['build_number']}", polls('pdc-a2-fa23-bcs-119', 4),
                     f"{earlier_batch['epochs']} x {earlier_batch['training_images']:,}", minutes(earlier_batch['run_minutes']),
                     f"{earlier_batch['accuracy']:.2%}", earlier_outcome['decision'] + f" (< {earlier_outcome['before']['accuracy']:.2%})"])
    rows.append(['Initial run, DistributedDataParallel', 'profile #2', polls('pdc-a2-fa23-bcs-119-profile', 2),
                 f"{initial['epochs']} x {initial['training_images']:,}", minutes(initial['run_minutes']), f"{initial['accuracy']:.2%}",
                 'released by release-initial #1'])
    if batch and outcome:
        rows.append(['Practice batch 2 retrain (GitHub push)', f"main #{outcome['build_number']}", polls('pdc-a2-fa23-bcs-119', 9),
                     f"{batch['epochs']} x {batch['training_images']:,}", minutes(batch['run_minutes']), f"{batch['accuracy']:.2%}",
                     outcome['decision'] + f" (> {outcome['before']['accuracy']:.2%})"])
    rows.append(['200-image HTTP check of live app', 'verify #3', polls('pdc-a2-fa23-bcs-119-verify', 3), '200 test images',
                 f"{run_info('pdc-a2-fa23-bcs-119-verify', 3).get('duration_minutes', 0):.2f} min (CPU job)", f"{serving['sample_accuracy']:.2%}",
                 'passed' if serving['passed'] else 'failed'])
    y = table(['Run', 'Jenkins build', 'Kaggle polls queued / running', 'Epochs x images', 'Kaggle train + eval', 'Test accuracy', 'Outcome'],
              rows, y, [128, 56, 62, 64, 58, 48, 103], align=['l', 'l', 'r', 'r', 'r', 'r', 'l'], size=6.8)
    y = paragraph('Kaggle status is polled every 60 s while a run is queued or running (up to 12 hours); only a Kaggle error fails a build. '
                  'Pushes without a batch CSV (main #8, #10) finish in seconds with "nothing to retrain".', y, size=7.4, color=MUTED)
    facts = [('Live web app', 'http://3.27.168.35:8000'), ('Jenkins job', 'http://3.27.168.35:8080/job/pdc-a2-fa23-bcs-119/'),
             ('GitHub repo', 'github.com/Hamad-Raza/pdc-a2-fa23-bcs-119'), ('Docker Hub image', 'hamadsyed848/fa23-bcs-119-food101'),
             ('Served model', f"{outcome['after']['model_version']} ({outcome['after']['accuracy']:.2%})" if outcome else initial['model_version']),
             ('EC2 VM', 'Ubuntu 24.04, t3.large: 2 vCPU, 8 GiB RAM'), ('Kaggle notebook', 'syedhamadraza/fa23-bcs-119-food-101-training')]
    top = y
    table(None, facts, top, [80, 222], size=7.2)
    shot('app', 'The live app identifying a non-dataset apple pie photo (Lisa Redfern, Wikimedia Commons, CC0).', top, 185,
         x=MARGIN + 316, width=203)

    # ------------------------------------------------------------------ page 2
    y = page('Jenkins', 'Freestyle job pdc-a2-fa23-bcs-119')
    y = paragraph('SCM is the GitHub repository (branch */main, full clone so HEAD~1 exists). Build trigger: GitHub hook trigger for '
                  'GITScm polling, fed by the webhook http://3.27.168.35:8080/github-webhook/. The Kaggle API token and the Docker Hub '
                  'token are Jenkins "Secret text" credentials bound as KAGGLE_API_TOKEN and DOCKERHUB_TOKEN; they never appear in '
                  'Git or the console. Concurrent builds are disabled. Authorization: "Logged-in users can do anything" with anonymous read.', y, size=8.2)
    top = y
    left = shot('jenkins-scm', 'Source Code Management: repository URL and */main.', top, 150, width=254)
    right = shot('jenkins-trigger', 'Build Triggers: GitHub hook trigger for GITScm polling.', top, 150, x=MARGIN + 265, width=254)
    top = min(left, right)
    left = shot('jenkins-build-step', 'Build Steps: one Execute shell step (exit code 2 = unstable).', top, 150, width=254)
    right = code('#!/usr/bin/env bash\nset -eu\nexport CI_PYTHON=/opt/pdc-a2/venv/bin/python\nbash scripts/jenkins-build.sh',
                 MARGIN + 265, top, 254, size=6.8, title='Execute shell (exactly as configured)')
    right = table(['Credential ID', 'Kind', 'Bound variable'],
                  [['kaggle-token', 'Secret text', 'KAGGLE_API_TOKEN'], ['dockerhub-token', 'Secret text', 'DOCKERHUB_TOKEN']],
                  right, [84, 70, 100], x=MARGIN + 265, size=6.8)
    top = min(left, right)
    script = (ROOT / 'scripts/jenkins-build.sh').read_text().replace('\r', '')
    left = code(script, MARGIN, top, 254, size=5.9, title='scripts/jenkins-build.sh')
    steps = [
        'Find the batch the latest commit added or changed: git diff --name-only HEAD~1 HEAD -- data/. None: print "nothing to retrain", exit 0.',
        'Verify both credentials (Docker Hub pull+push scope, Kaggle API) before spending GPU time.',
        'Upload the batch CSV, split.py, config and run.json as a new version of the private batch dataset; wait until kaggle datasets status is ready.',
        'kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4. train.py prints the GPU count and refuses anything but 2 x T4.',
        'Poll kaggle kernels status every 60 s while queued/running, up to 12 hours; fail only if Kaggle reports error/cancelled.',
        'kaggle kernels output: download model.pt and metrics.json; check run ID, batch name and SHA-256.',
        'Gate: curl $APP_URL/accuracy (0 if the app is down). Not better: print "model rejected", exit 0.',
        'Better: docker build, health-check a candidate container, push :build-$BUILD_NUMBER and :latest, docker rm -f, '
        'docker run -d --restart always -p 8000:8000, version the checkpoint dataset, print "model deployed".',
    ]
    sy = subhead('What scripts/pipeline.py does on each push', top - 2, x=MARGIN + 265)
    for number, text in enumerate(steps, 1):
        c.setFillColor(BLUE)
        c.setFont('Helvetica-Bold', 7.2)
        c.drawString(MARGIN + 265, sy, f'{number}.')
        sy = paragraph(text, sy, size=7.2, x=MARGIN + 277, width=242) + 1

    # ------------------------------------------------------------------ page 3
    y = page('Dockerfile', 'serving image and Kaggle kernel metadata')
    c.setFillColor(INK)
    left = code((ROOT / 'Dockerfile').read_text().replace('\r', ''), MARGIN, y, 254, size=6.1, title='Dockerfile')
    right = code((ROOT / 'kaggle/kernel-metadata.json').read_text().replace('\r', ''), MARGIN + 265, y, 254, size=6.1,
                 title='kaggle/kernel-metadata.json')
    y = min(left, right)
    y = paragraph('The image is CPU-only PyTorch with FastAPI. It copies the exact model.pt and metrics.json downloaded from Kaggle; '
                  'at start-up the app refuses to serve unless the SHA-256 in metrics.json matches model.pt, so GET /accuracy always '
                  'describes the served model. It runs as an unprivileged user with a /health check. kernel-metadata.json enables '
                  'GPU and internet and mounts Food-101, the private batch dataset and the private checkpoint dataset. If the checkpoint '
                  'holds a model.pt, train.py retrains it for 5 epochs on the batch plus 30,000 random train.txt images; otherwise it '
                  'trains from ImageNet weights for 18 epochs on all of train.txt.', y, size=8)
    y = shot('dockerhub', 'Public Docker Hub repository hamadsyed848/fa23-bcs-119-food101: latest, build-9 and earlier versioned tags (cropped).',
             y, 300, width=CONTENT, crop=(30, 60, 1300, 840))
    top = y
    tags = [['latest', short(outcome['docker_digest_after']) if outcome else '-', 'currently served (= build-9)'],
            ['build-9', short(outcome['docker_digest_after']) if outcome else '-', 'practice batch 2, deployed'],
            [initial['model_version'], short(outcome['docker_digest_before']) if outcome else '-', 'DDP initial model'],
            ['build-initial-4', short(earlier_outcome['docker_digest_before']) if earlier_outcome else '-', 'superseded first attempt']]
    ly = subhead('Image tags and digests', top)
    table(['Tag', 'Digest', 'Meaning'], tags, ly, [122, 62, 106], size=6.6)
    ry = subhead('Container replacement on EC2 (deploy step)', top, x=MARGIN + 300)
    run_cmd = 'docker rm -f fa23-bcs-119-food101\ndocker run -d --name fa23-bcs-119-food101 \\\n  --restart always -p 8000:8000 \\\n  hamadsyed848/fa23-bcs-119-food101:build-9'
    ry = code(run_cmd, MARGIN + 300, ry, 219, size=6.2)
    paragraph('Each deploy pushes two tags, :build-$BUILD_NUMBER and :latest. A rejected model pushes nothing, so the '
              'latest digest stays identical (checked for main #4).', ry, size=7.2, x=MARGIN + 300, width=219)

    # ------------------------------------------------------------------ page 4
    y = page('Console log', 'part 1: initial training on 2 x T4')
    y = paragraph(f"The Part-I model was trained from ImageNet weights for {initial['epochs']} epochs on all "
                  f"{initial['training_images']:,} train.txt images and evaluated on all {initial['test_images']:,} test.txt images. "
                  'DistributedDataParallel runs one process per T4; images are decoded once into a uint8 memory map on Kaggle '
                  'scratch disk (shared by both processes, never downloaded). The measured time includes that preparation, '
                  'all 18 epochs and the test evaluation; the separate 1-GPU and 2-GPU benchmark epochs are excluded.', y, size=8)
    excerpt = []
    for line in initial_log:
        if re.search(r'^(train=|GPU count|GPU \d:|Kaggle-only mapped cache|DDP rank \d/2|benchmark epoch|Measured DDP)', line):
            excerpt.append(line.replace('Measured DDP epoch speedup: ', 'speedup: ')[:96])
    seen, compact = set(), []
    for line in excerpt:
        if line not in seen:
            seen.add(line)
            compact.append(line)
    for row in initial_epochs:
        if row['epoch'] in (1, 2, 9, initial['epochs'] - 1, initial['epochs']):
            compact.append(f"initial epoch={row['epoch']}/{initial['epochs']} gpus=2 seconds={row['seconds']:.2f} "
                           f"loss={row['loss']:.4f} train_acc={row['train_accuracy']:.4f}")
        elif row['epoch'] == 10:
            compact.append('   ... epochs 3-8 and 10-16 omitted (all in the attached log) ...')
    compact.append(f"test top-1 accuracy on {initial['test_images']:,} images: {initial['accuracy']:.4f}")
    top = y
    left = code('\n'.join(compact), MARGIN, top, 286, size=5.6, title='Kaggle notebook log (excerpt, unedited lines)')
    right = line_chart('Train accuracy per epoch (initial DDP run)', [r['train_accuracy'] for r in initial_epochs],
                       MARGIN + 296, top - 6, 223, 128, (0.5, 1.0), reference=(initial['accuracy'], f"test {initial['accuracy']:.1%}"))
    mean_epoch = sum(r['seconds'] for r in initial_epochs) / len(initial_epochs)
    right = table(None, [('GPUs (logged)', '2 x Tesla T4'), ('Mean epoch time', f'{mean_epoch:.1f} s'),
                         ('Image cache preparation', f"{initial['cache_seconds'] / 60:.1f} min"),
                         ('train_minutes reported', minutes(initial['train_minutes'])),
                         ('Test accuracy', f"{initial['accuracy']:.4%}")], right, [118, 105], x=MARGIN + 296, size=6.8)
    top = min(left, right)
    left = shot('initial-console', 'Jenkins release-initial #1: guarded release of this model ends with "model deployed".', top, 215,
                width=330, crop=(20, 0, 1260, 500))
    right = shot('accuracy', 'Live GET /accuracy now (after batch 2; cropped). gpus and train_minutes still describe this initial run.',
                 top, 150, x=MARGIN + 340, width=179, crop=(0, 0, 440, 160))
    y = min(left, right)
    if earlier and earlier['model_version'] != initial['model_version']:
        paragraph(f"Earlier attempt (kept for honesty): the first initial run used nn.DataParallel and took {earlier['train_minutes']:.2f} "
                  f"minutes at {earlier['accuracy']:.2%} test accuracy, outside the 30-90 minute range, and its 2-GPU epoch was slower "
                  f"than 1 GPU ({earlier['speedup']['ratio']:.3f}x). It was replaced before grading by the fresh DDP run above, not by "
                  'editing any number. Its real metrics and logs are attached under attempts/original.', y, size=7.6, color=MUTED)

    # ------------------------------------------------------------------ page 5
    y = page('Console log', f"part 2: one complete batch build (main #{outcome['build_number'] if outcome else '?'})")
    if outcome:
        info = run_info('pdc-a2-fa23-bcs-119', outcome['build_number'])
        counts = info.get('kaggle_status_polls', {})
        y = paragraph('A 1,000-row practice CSV built only from my train.txt was pushed as its own commit. The webhook started the job '
                      'with no manual step. The table follows the console from start to finish (full console attached).', y, size=8)
        timeline = [
            ['1', 'Started by GitHub push by Hamad-Raza; checkout of the pushed commit', 'trigger'],
            ['2', 'Detected batch: data/practice_batch_02.csv', 'git diff HEAD~1 HEAD -- data/'],
            ['3', 'Docker Hub repository read/write access verified; Kaggle API credential verified', 'Jenkins credentials'],
            ['4', 'Upload successful: practice_batch_02.csv, run.json ... dataset status: ready', 'kaggle datasets version'],
            ['5', 'Kernel version 3 successfully pushed (--accelerator NvidiaTeslaT4)', 'kaggle kernels push -p kaggle/'],
            ['6', f"status QUEUED for {counts.get('QUEUED', 0)} poll(s), RUNNING for {counts.get('RUNNING', 0)} polls, then COMPLETE",
             'kaggle kernels status, 60 s'],
            ['7', 'Output file downloaded: metrics.json, model.pt, test.txt, train.txt, notebook log', 'kaggle kernels output'],
            ['8', f"Gate: candidate {batch['accuracy']:.6f} > live {outcome['before']['accuracy']:.6f}", 'curl $APP_URL/accuracy'],
            ['9', f"build-9: digest sha256:{short(outcome['docker_digest_after'])}...; latest: same digest", 'docker build / push x2'],
            ['10', 'Container replaced and healthy; checkpoint dataset version ready', 'docker rm -f; docker run -d'],
            ['11', f"model deployed -- Finished: SUCCESS ({info.get('duration_minutes', 0):.1f} min in total)", 'final lines'],
        ]
        y = table(['#', 'Console evidence', 'Command / source'], timeline, y, [18, 360, 141], size=6.9)
        top = y
        epoch_rows = [[str(r['epoch']), f"{r['seconds']:.1f} s", f"{r['loss']:.4f}", f"{r['train_accuracy']:.4f}"] for r in batch_epochs]
        ly = subhead('Retraining epochs (Kaggle log)', top)
        ly = table(['Epoch', 'Time', 'Loss', 'Train acc.'], epoch_rows, ly, [40, 54, 54, 56], size=6.8, align=['l', 'r', 'r', 'r'])
        ly = paragraph(f"{batch['training_images']:,} images per epoch: 1,000 batch rows + 30,000 random train.txt rows. "
                       f"Train + test evaluation: {batch['run_minutes']:.2f} min.", ly, size=7.2, width=204)
        compare = [['Live accuracy before', f"{earlier_outcome['before']['accuracy']:.6f}" if earlier_outcome else '-', f"{outcome['before']['accuracy']:.6f}"],
                   ['Candidate accuracy', f"{earlier_outcome['candidate_accuracy']:.6f}" if earlier_outcome else '-', f"{outcome['candidate_accuracy']:.6f}"],
                   ['Console decision', earlier_outcome['decision'] if earlier_outcome else '-', outcome['decision']],
                   ['model_version after', earlier_outcome['after']['model_version'] if earlier_outcome else '-', outcome['after']['model_version']],
                   ['trained_on_batch after', earlier_outcome['after']['trained_on_batch'] if earlier_outcome else '-', outcome['after']['trained_on_batch']],
                   ['latest digest before', short(earlier_outcome['docker_digest_before']) if earlier_outcome else '-', short(outcome['docker_digest_before'])],
                   ['latest digest after', short(earlier_outcome['docker_digest_after']) if earlier_outcome else '-', short(outcome['docker_digest_after'])],
                   ['Consistent with the rules', 'yes: nothing changed' if earlier_outcome else '-', 'yes: all changed']]
        ry = subhead('Both possible outcomes were tested', top, x=MARGIN + 214)
        ry = table(['', f"main #{earlier_outcome['build_number']} (batch 1)" if earlier_outcome else 'earlier', f"main #{outcome['build_number']} (batch 2)"],
                   compare, ry, [102, 101, 102], x=MARGIN + 214, size=6.8)
        top = min(ly, ry)
        y = shot('batch-console', f"End of main #{outcome['build_number']}: checkpoint versioned, \"model deployed\", Finished: SUCCESS.", top, 240, width=CONTENT, crop=(20, 0, 1260, 540))
        paragraph('The gate is a strict greater-than. On rejection the live metrics, Docker digest and checkpoint stay exactly the same; '
                  'on deployment model_version, trained_on_batch and the image all change, while gpus and train_minutes keep '
                  'describing the first full training run.', y, size=7.6, color=MUTED)

    # ------------------------------------------------------------------ page 6
    y = page('Speedup', 'measured on Kaggle T4 x2')
    speedup = initial['speedup']
    rows = [['First full training (Part I), DDP', f"{initial['epochs']} x {initial['training_images']:,}", minutes(initial['run_minutes'])]]
    if batch:
        rows.append(['Retrain on practice batch 2, DataParallel', f"{batch['epochs']} x {batch['training_images']:,}", minutes(batch['run_minutes'])])
        rows.append(['First training / retrain', '', f"{initial['run_minutes'] / batch['run_minutes']:.2f}x"])
    rows += [['One epoch on 1 GPU (DDP benchmark)', '70,700 images', f"{speedup['one_gpu_epoch_seconds']:.2f} s"],
             ['One epoch on 2 GPUs (DDP benchmark)', '70,700 images', f"{speedup['two_gpu_epoch_seconds']:.2f} s"],
             ['Speedup = 1-GPU time / 2-GPU time', '', f"{speedup['ratio']:.3f}x (efficiency {speedup['ratio'] / 2:.0%})"]]
    y = table(['Measurement', 'Epochs x images', 'Measured value'], rows, y, [250, 120, 149], align=['l', 'r', 'r'], size=7.4)
    top = y
    bars = []
    if earlier:
        bars += [('DataParallel, 1 GPU', earlier['speedup']['one_gpu_epoch_seconds'], SERIES_1),
                 ('DataParallel, 2 GPUs', earlier['speedup']['two_gpu_epoch_seconds'], SERIES_2)]
    bars += [('DDP, 1 GPU', speedup['one_gpu_epoch_seconds'], SERIES_1), ('DDP, 2 GPUs', speedup['two_gpu_epoch_seconds'], SERIES_2)]
    left = hbar_chart('One training epoch (70,700 images), seconds', bars, MARGIN, top, 254, 's',
                      legend=[('1 GPU', SERIES_1), ('2 GPUs', SERIES_2)])
    run_bars = []
    if earlier:
        run_bars.append(('Initial, DataParallel', earlier['run_minutes'], SERIES_1))
    run_bars.append(('Initial, DDP (served)', initial['run_minutes'], SERIES_1))
    if earlier_batch:
        run_bars.append(('Retrain, batch 1', earlier_batch['run_minutes'], SERIES_1))
    if batch:
        run_bars.append(('Retrain, batch 2', batch['run_minutes'], SERIES_1))
    right = hbar_chart('Kaggle training + evaluation time, minutes', run_bars, MARGIN + 265, top, 254, 'min',
                       reference=(30, 90, 'graded range for the first run: 30-90 min'), value_format='{:.1f}')
    y = min(left, right)
    y = paragraph('Why the two parallel versions scale so differently: nn.DataParallel runs one Python process that splits every batch, '
                  'copies the replicas to both GPUs and gathers outputs on GPU 0 each step, while JPEG decoding on the 4 CPU cores '
                  'was already the bottleneck; adding a GPU therefore added overhead (0.93x). DistributedDataParallel starts one process '
                  'per GPU, gives each a disjoint half of every epoch (DistributedSampler, same global batch of 128), overlaps the '
                  'gradient all-reduce with the backward pass, and reads pre-decoded uint8 images, so the GPUs stay busy: '
                  f"{speedup['one_gpu_epoch_seconds']:.0f} s falls to {speedup['two_gpu_epoch_seconds']:.0f} s, "
                  f"{speedup['ratio']:.2f}x of the ideal 2x. Retraining is shorter overall (5 x 31,000 images instead of 18 x 70,700) "
                  'but uses the simpler DataParallel path without the cache, so each retrain image costs more time.', y, size=7.8)
    top = y
    left = shot('serving-console', 'Jenkins verify #3: a Kaggle CPU notebook sent 200 test.txt images to POST /predict (cropped).', top, 260,
                width=300, crop=(20, 0, 1000, 640))
    checks = [(name.replace('_', ' '), 'pass' if passed else 'FAIL') for name, passed in serving['checks'].items()]
    ry = subhead('Grading-style serving check', top - 2, x=MARGIN + 312)
    ry = table(None, [('Correct predictions', f"{serving['correct']} / {serving['sample_size']} = {serving['sample_accuracy']:.1%}"),
                      ('Reported /accuracy', f"{serving['reported_accuracy']:.2%}"),
                      ('Difference', f"{serving['difference'] * 100:.2f} points (limit 8)")], ry, [88, 119], x=MARGIN + 312, size=6.8)
    table(None, checks, ry, [160, 47], x=MARGIN + 312, size=6.4, align=['l', 'r'])

    c.save()
    writer = PdfWriter()
    writer.append(PdfReader(BytesIO(memory.getvalue())))
    for file in sorted(EVIDENCE.rglob('*')):
        if file.is_file() and file.suffix in ('.json', '.log', '.txt', '.csv'):
            writer.add_attachment(str(file.relative_to(EVIDENCE)).replace('/', '__').replace('\\', '__'), file.read_bytes())
    for source in ['Dockerfile', 'kaggle/kernel-metadata.json', 'scripts/jenkins-build.sh', 'scripts/pipeline.py']:
        writer.add_attachment(source.replace('/', '__'), (ROOT / source).read_bytes())
    target = EVIDENCE / 'preview.pdf' if args.preview else ROOT / 'FA23-BCS-119.pdf'
    with target.open('wb') as stream:
        writer.write(stream)
    reader = PdfReader(target)
    images = sum(len(p.images) for p in reader.pages)
    if len(reader.pages) > 6 or (images < 8 and not args.preview):
        raise RuntimeError('Report page or screenshot requirement was not met')
    print(json.dumps({'pdf': str(target), 'pages': len(reader.pages), 'screenshots': images,
                      'generated_utc': datetime.now(timezone.utc).isoformat()}, indent=2))


if __name__ == '__main__':
    main()
