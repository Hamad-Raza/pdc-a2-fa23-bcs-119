"""Download public Jenkins evidence and verify the real batch deployment outcome."""
import argparse
from datetime import datetime, timezone
import json
import re
from pathlib import Path
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'report/evidence'
JENKINS = 'http://3.27.168.35:8080'
APP = 'http://3.27.168.35:8000'
JOB = 'pdc-a2-fa23-bcs-119'
TAGS = 'https://hub.docker.com/v2/repositories/hamadsyed848/fa23-bcs-119-food101/tags/'


def get(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read()


def json_get(url):
    return json.loads(get(url))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def latest_digest():
    return next(row['digest'] for row in json_get(TAGS)['results'] if row['name'] == 'latest')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['before', 'after', 'serving'])
    parser.add_argument('--build', type=int)
    args = parser.parse_args()
    if args.action == 'before':
        target = EVIDENCE / 'batch/before.json'
        if target.exists():
            raise ValueError('A pre-batch baseline already exists; do not overwrite evidence')
        value = {'accuracy_response': json_get(APP + '/accuracy'), 'docker_digest': latest_digest()}
        save(target, value)
        print(json.dumps(value, indent=2))
        return
    if not args.build:
        parser.error('--build is required to collect a specific completed build')
    job = JOB + ('-verify' if args.action == 'serving' else '')
    base = JENKINS + '/job/' + job + '/' + str(args.build) + '/'
    data = json_get(base + 'api/json')
    if data['building']:
        raise ValueError('The selected build is still running')
    folder = EVIDENCE / ('serving' if args.action == 'serving' else 'batch')
    folder.mkdir(parents=True, exist_ok=True)
    console = get(base + 'consoleText')
    (folder / 'console.log').write_bytes(console)
    serving_prefix=None
    if args.action=='serving':
        matches=[]
        for artifact in data['artifacts']:
            found=re.search(r'(.runtime/serving-check-(\d{8}T\d{6}Z)/output/)',artifact['relativePath'])
            if found and artifact['fileName']=='serving-check.json':
                timestamp=datetime.strptime(found.group(2),'%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc).timestamp()*1000
                if data['timestamp']-2000<=timestamp<=data['timestamp']+data['duration']+2000:
                    matches.append(found.group(1))
        if not matches:
            raise ValueError('This build has no new serving-check output; refusing stale previous results')
        serving_prefix=max(matches)
    for artifact in data['artifacts']:
        name = artifact['fileName']
        if name in ('serving-check.json', 'prediction-check.csv') and args.action == 'serving' and artifact['relativePath'].startswith(serving_prefix):
            (folder / name).write_bytes(get(base + 'artifact/' + urllib.parse.quote(artifact['relativePath'])))
        elif args.action == 'after' and ('evidence-build-' + str(args.build) + '/') in artifact['relativePath']:
            if name == 'metrics.json' or name.endswith('.log'):
                (folder / name).write_bytes(get(base + 'artifact/' + urllib.parse.quote(artifact['relativePath'])))
    if args.action == 'serving':
        report = json.loads((folder/'serving-check.json').read_text())
        print(json.dumps(report, indent=2))
        return
    if data['result'] != 'SUCCESS':
        raise ValueError('The batch build did not succeed; see the saved real console')
    before = json.loads((folder/'before.json').read_text())
    candidate = json.loads((folder/'metrics.json').read_text())
    after = json_get(APP+'/accuracy')
    digest = latest_digest()
    improved = candidate['accuracy'] > before['accuracy_response']['accuracy']
    decision = 'model deployed' if improved else 'model rejected'
    if decision not in console.decode().splitlines():
        raise ValueError('Console outcome does not match the measured accuracy gate')
    if improved:
        if any(after[key] != candidate[key] for key in after):
            raise ValueError('Deployed metrics do not describe the candidate')
        if digest == before['docker_digest']:
            raise ValueError('An improvement did not produce a new Docker image')
    elif after != before['accuracy_response'] or digest != before['docker_digest']:
        raise ValueError('A rejected model changed live metrics or the Docker image')
    if any(after[key] != before['accuracy_response'][key] for key in ('gpus','train_minutes')):
        raise ValueError('Immutable first-run evidence changed')
    causes = [cause for action in data['actions'] for cause in action.get('causes', [])]
    if not any('GitHubPushCause' in cause.get('_class','') for cause in causes):
        raise ValueError('This build was not started by the real GitHub push webhook')
    value = {'build_number':args.build,'result':data['result'],'decision':decision,
             'before':before['accuracy_response'],'candidate_accuracy':candidate['accuracy'],
             'after':after,'docker_digest_before':before['docker_digest'],
             'docker_digest_after':digest,'causes':causes,'consistency_checks_passed':True}
    save(folder/'outcome.json', value)
    print(json.dumps(value, indent=2))


if __name__ == '__main__':
    main()
