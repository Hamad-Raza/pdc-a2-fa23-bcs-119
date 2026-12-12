"""Run a separate Kaggle GPU experiment without altering production state."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.pipeline import command,submitted_kernel_reference,wait_for_kaggle


def main():
    settings=json.loads((ROOT/'config/deployment.json').read_text())
    config=json.loads((ROOT/'config/FA23-BCS-119.json').read_text())
    folder=ROOT/'.runtime'/('performance-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    code=folder/'notebook';out=folder/'output'
    code.mkdir(parents=True);out.mkdir()
    shutil.copy2(ROOT/'kaggle/profile/profile.py',code/'profile.py')
    identifier=settings['kaggle_username']+'/fa23-bcs-119-performance-profile'
    metadata={'id':identifier,'title':'FA23 BCS 119 Performance Profile','code_file':'profile.py',
              'language':'python','kernel_type':'script','is_private':True,'enable_gpu':True,
              'enable_internet':True,'machine_shape':'NvidiaTeslaT4',
              'dataset_sources':[config['dataset'],settings['kaggle_username']+'/'+settings['batch_dataset_slug']],
              'competition_sources':[],'kernel_sources':[]}
    (code/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    pushed=command(['kaggle','kernels','push','-p',code,'--accelerator','NvidiaTeslaT4'])
    reference=submitted_kernel_reference(pushed.stdout,identifier)
    (folder/'submission.json').write_text(json.dumps({'reference':reference},indent=2)+'\n')
    wait_for_kaggle('kernels',reference,seconds=settings['kaggle_wait_seconds'],interval=settings['poll_seconds'])
    command(['kaggle','kernels','output',reference,'-p',out,'--force'])
    print((out/'performance-profile.json').read_text(),flush=True)


if __name__=='__main__':
    main()
