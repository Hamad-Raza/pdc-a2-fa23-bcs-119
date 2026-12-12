"""Launch a CPU Kaggle notebook to test the deployed service on 200 test images."""
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.pipeline import command, submitted_kernel_reference, wait_for_kaggle


def main():
    settings=json.loads((ROOT/'config/deployment.json').read_text())
    config=json.loads((ROOT/'config/FA23-BCS-119.json').read_text())
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    folder=ROOT/'.runtime'/('serving-check-'+stamp)
    code=folder/'notebook'
    output=folder/'output'
    code.mkdir(parents=True)
    output.mkdir()
    params={'app_url':settings['app_url']}
    source=(ROOT/'kaggle/verify/verify.py').read_text()
    (code/'verify.py').write_text('VERIFY_SETTINGS = '+repr(params)+'\n'+source)
    identifier=settings['kaggle_username']+'/fa23-bcs-119-serving-check'
    metadata={'id':identifier, 'title':'FA23 BCS 119 Serving Check', 'code_file':'verify.py',
              'language':'python', 'kernel_type':'script', 'is_private':True,
              'enable_gpu':False, 'enable_internet':True,
              'dataset_sources':[config['dataset'],settings['kaggle_username']+'/'+settings['batch_dataset_slug']],
              'competition_sources':[], 'kernel_sources':[]}
    (code/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    pushed=command(['kaggle','kernels','push','-p',code])
    reference=submitted_kernel_reference(pushed.stdout,identifier)
    (folder/'submission.json').write_text(json.dumps({'reference':reference},indent=2)+'\n')
    wait_for_kaggle('kernels',reference,seconds=settings['kaggle_wait_seconds'],interval=settings['poll_seconds'])
    command(['kaggle','kernels','output',reference,'-p',output,'--force'])
    report=json.loads((output/'serving-check.json').read_text())
    print(json.dumps(report,indent=2),flush=True)
    if report.get('student_id') != config['student_id'] or not report.get('passed'):
        raise RuntimeError('The deployed app did not pass every grading-style serving check; see serving-check.json')


if __name__ == '__main__':
    main()
