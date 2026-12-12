"""Run the grader-style HTTP checks on Kaggle, where Food-101 stays mounted."""
import csv
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid


def get_json(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.load(response)


def predict(url, path):
    boundary = "pdc" + uuid.uuid4().hex
    head = (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{path.name}"\r\n'
            'Content-Type: image/jpeg\r\n\r\n').encode()
    body = head + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(url, data=body,
        headers={"Content-Type": "multipart/form-data; boundary=" + boundary})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def main():
    settings = globals()["VERIFY_SETTINGS"]
    inputs, output = Path('/kaggle/input'), Path('/kaggle/working')
    configs = list(inputs.rglob('FA23-BCS-119.json'))
    if len(configs) != 1:
        raise ValueError('Expected the personal config in the attached batch dataset')
    config_file = configs[0]
    config = json.loads(config_file.read_text())
    roots = [path.parent.parent for path in inputs.rglob('classes.txt')
             if path.parent.name == 'meta' and (path.parent.parent / 'images').is_dir()]
    if len(roots) != 1:
        raise ValueError('Cannot identify Food-101')
    food = roots[0]
    subprocess.run([sys.executable, str(config_file.parent / 'split.py'), str(config_file), str(food), str(output)], check=True)
    ids = (output / 'test.txt').read_text().splitlines()
    if len(ids) != 20200:
        raise ValueError('Unexpected test split size')
    classes = set((food / 'meta/classes.txt').read_text().splitlines())
    base = settings['app_url'].rstrip('/')
    before = get_json(base + '/accuracy')
    required = {'accuracy','model_version','trained_on_batch','gpus','train_minutes','student_id'}
    contract = set(before) == required and before.get('student_id') == config['student_id']
    sample = random.Random(config['seed'] + 200).sample(ids, 200)
    records, correct = [], 0
    started = time.perf_counter()
    for index, image_id in enumerate(sample, 1):
        expected = image_id.split('/')[0]
        result, error = {}, ''
        tick = time.perf_counter()
        for attempt in range(3):
            try:
                result = predict(base + '/predict', food / 'images' / (image_id + '.jpg'))
                confidence = result.get('confidence')
                if result.get('label') not in classes or isinstance(confidence, bool) or not isinstance(confidence, (int,float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
                    raise ValueError('Invalid prediction response')
                break
            except (OSError, ValueError) as exc:
                error = type(exc).__name__
                if attempt < 2:
                    time.sleep(1)
        else:
            result = {}
        matched = result.get('label') == expected
        correct += int(matched)
        records.append({'image_id':image_id, 'expected_label':expected,
                        'predicted_label':result.get('label',''), 'confidence':result.get('confidence',''),
                        'correct':matched, 'seconds':time.perf_counter()-tick,
                        'error':error if not result else ''})
        if index % 25 == 0:
            print(f'HTTP prediction check: {index}/200, correct={correct}', flush=True)
    after = get_json(base + '/accuracy')
    observed = correct / 200
    reported = before.get('accuracy')
    numeric_accuracy = isinstance(reported,(int,float)) and not isinstance(reported,bool) and math.isfinite(reported) and 0 <= reported <= 1
    minutes = before.get('train_minutes')
    checks = {
        'accuracy_contract': contract,
        'reported_accuracy_at_least_070': numeric_accuracy and reported >= .70,
        'initial_training_used_two_gpus': before.get('gpus') == 2,
        'initial_training_minutes_in_30_to_90': isinstance(minutes,(int,float)) and 30 <= minutes <= 90,
        'sample_accuracy_at_least_065': observed >= .65,
        'within_eight_percentage_points': numeric_accuracy and abs(observed-reported) <= .08,
        'all_predictions_have_valid_json': all(not row['error'] for row in records),
        'model_unchanged_during_check': before == after,
    }
    report = {'student_id':config['student_id'], 'app_url':base, 'model_version':before.get('model_version'),
              'sample_size':200, 'correct':correct, 'sample_accuracy':observed,
              'reported_accuracy':reported, 'difference':abs(observed-reported) if numeric_accuracy else None,
              'elapsed_seconds':time.perf_counter()-started, 'checks':checks,
              'passed':all(checks.values()), 'accuracy_response':before}
    (output/'serving-check.json').write_text(json.dumps(report,indent=2)+'\n')
    with (output/'prediction-check.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
