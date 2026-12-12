"""Run a separate Kaggle GPU experiment without altering production state."""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import shutil
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.pipeline import (command,submitted_kernel_reference,wait_for_kaggle,
                              create_or_version,dataset_metadata,WaitExpired)
from app.artifact import validate_artifact


def download_when_finished(settings,reference,output):
    try:
        wait_for_kaggle('kernels',reference,seconds=settings['kaggle_wait_seconds'],interval=settings['poll_seconds'])
    except WaitExpired:
        raise
    except RuntimeError:
        command(['kaggle','kernels','output',reference,'-p',output,'--force'],check=False)
        for logfile in output.glob('*.log'):
            text=logfile.read_text(errors='replace')
            try:
                text=''.join(row.get('data','') for row in json.loads(text))
            except (ValueError,TypeError,AttributeError):
                pass
            print('Actual failed Kaggle log tail:',logfile.name,flush=True)
            print('\n'.join(text.splitlines()[-45:]),flush=True)
        raise
    command(['kaggle','kernels','output',reference,'-p',output,'--force'])


def finish_candidate(settings,state,pending):
    reference=state['reference']
    if not reference.startswith(settings['kaggle_username']+'/'):
        raise ValueError('Candidate reference owner does not match settings')
    output=ROOT/state['output']
    output.mkdir(parents=True,exist_ok=True)
    download_when_finished(settings,reference,output)
    metrics=validate_artifact(output)
    run=state['run']
    if metrics['run_id']!=run['run_id'] or metrics['model_version']!=run['model_version'] or metrics['trained_on_batch']!='none':
        raise ValueError('Fresh candidate artifacts do not match the actual submitted initial run')
    checks={'accuracy_at_least_070':metrics['accuracy']>=.70,
            'training_minutes_in_range':30<=metrics['train_minutes']<=90,
            'gpus_two':metrics['gpus']==2,'epochs_15_to_20':15<=metrics['epochs']<=20,
            'training_split_size':metrics['training_images']==70700,'test_split_size':metrics['test_images']==20200}
    result={'reference':reference,'model_version':metrics['model_version'],'checks':checks,
            'passed':all(checks.values()),'deployed':False,'output':str(output.relative_to(ROOT))}
    (output.parent/'initial-candidate-checks.json').write_text(json.dumps(result,indent=2)+'\n')
    pending.unlink()
    print(json.dumps(result,indent=2),flush=True)
    print('Fresh initial candidate measured; live app and original evidence are unchanged.',flush=True)


def select_candidate_profile(profile):
    measurements=profile['measurements']
    choices=[]
    cache_estimate=profile['cache_seconds']/profile['sample_size']*90900/60
    for item in measurements:
        if not item.get('optimized') or item.get('gpus')!=2 or 'error' in item:
            continue
        single=next((x for x in measurements if x.get('optimized') and x.get('gpus')==1 and
                     x.get('batch_size')==item['batch_size'] and 'error' not in x),None)
        if single:
            estimate=item['projected_18_epoch_training_minutes_excluding_cache_and_evaluation']+cache_estimate+5
            if 45<=estimate<=80:
                choices.append((estimate,item))
    return min(choices,key=lambda pair:abs(pair[0]-60)) if choices else None


def train_candidate(settings,config,folder,profile):
    choice=select_candidate_profile(profile)
    if choice is None:
        print('No measured variant estimates 45-80 minutes with margin inside the rubric; no full training submitted.',flush=True)
        return
    estimate,selected=choice
    print(f'Selected measured batch size {selected["batch_size"]}; conservative projected total {estimate:.1f} minutes (estimate only)',flush=True)
    batch_ref=settings['kaggle_username']+'/fa23-bcs-119-food101-fast-batches'
    checkpoint_ref=settings['kaggle_username']+'/fa23-bcs-119-food101-fast-checkpoint'
    if settings['checkpoint_dataset_slug']==checkpoint_ref.split('/')[1] or settings['batch_dataset_slug']==batch_ref.split('/')[1]:
        raise RuntimeError('Experiment dataset names are in production use; refusing to overwrite them')
    batch_folder=folder/'fresh-batch';checkpoint=folder/'empty-checkpoint';code=folder/'fresh-notebook'
    dataset_metadata(batch_folder,batch_ref,'FA23 BCS119 Food101 Fast Batches')
    dataset_metadata(checkpoint,checkpoint_ref,'FA23 BCS119 Food101 Fast Checkpoint')
    (checkpoint/'README.txt').write_text('Isolated fresh-initial experiment; no production model attached.\n')
    for source in [ROOT/'config/FA23-BCS-119.json',ROOT/'split.py']:
        shutil.copy2(source,batch_folder/source.name)
    run_id=uuid.uuid4().hex
    run={'run_id':run_id,'model_version':'build-initial-fast-'+datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S'),
         'batch_file':None,'replay_seed':int(run_id[:8],16),
         'training':{key:settings[key] for key in ['initial_epochs','retrain_epochs','replay_size','learning_rate']}}
    run['training'].update({'batch_size':selected['batch_size'],'workers':2,'cache_images':True})
    # Smaller batches perform more optimizer updates per epoch.
    run['training']['learning_rate']*=min(1,selected['batch_size']/128)
    if profile.get('backend')=='ddp':
        run['training']['distributed']=True
        shutil.copy2(ROOT/'kaggle/ddp_worker.py',batch_folder/'ddp_worker.py')
    (batch_folder/'run.json').write_text(json.dumps(run,indent=2)+'\n')
    create_or_version(batch_folder,batch_ref,'Fresh initial '+run_id,settings,allow_create=True)
    create_or_version(checkpoint,checkpoint_ref,'Initialize isolated experiment',settings,allow_create=True)
    code.mkdir()
    shutil.copy2(ROOT/'kaggle/train.py',code/'train.py')
    identifier=settings['kaggle_username']+'/fa23-bcs-119-food-101-fast-training'
    metadata={'id':identifier,'title':'FA23 BCS 119 Food 101 Fast Training','code_file':'train.py',
              'language':'python','kernel_type':'script','is_private':True,'enable_gpu':True,
              'enable_internet':True,'machine_shape':'NvidiaTeslaT4','dataset_sources':[config['dataset'],batch_ref,checkpoint_ref],
              'competition_sources':[],'kernel_sources':[]}
    (code/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    pushed=command(['kaggle','kernels','push','-p',code,'--accelerator','NvidiaTeslaT4'])
    reference=submitted_kernel_reference(pushed.stdout,identifier)
    state={'reference':reference,'run':run,'output':str((folder/'initial-output').relative_to(ROOT))}
    pending=ROOT/'.runtime/pending-fast-initial.json'
    pending.write_text(json.dumps(state,indent=2)+'\n')
    finish_candidate(settings,state,pending)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-candidate',action='store_true',help='After measured profiling, run an isolated fresh initial candidate only if the estimated time fits')
    parser.add_argument('--ddp',action='store_true',help='Measure one GPU per process instead of DataParallel')
    args=parser.parse_args()
    settings=json.loads((ROOT/'config/deployment.json').read_text())
    config=json.loads((ROOT/'config/FA23-BCS-119.json').read_text())
    pending=ROOT/'.runtime/pending-fast-initial.json'
    if pending.exists():
        finish_candidate(settings,json.loads(pending.read_text()),pending)
        return
    folder=ROOT/'.runtime'/('performance-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    code=folder/'notebook';out=folder/'output'
    code.mkdir(parents=True);out.mkdir()
    filename='benchmark_ddp.py' if args.ddp else 'benchmark_training.py'
    shutil.copy2(ROOT/'kaggle/profile'/filename,code/filename)
    sources=[config['dataset'],settings['kaggle_username']+'/'+settings['batch_dataset_slug']]
    if args.ddp:
        tools=folder/'tools';reference=settings['kaggle_username']+'/fa23-bcs-119-ddp-tools'
        dataset_metadata(tools,reference,'FA23 BCS119 DDP Tools')
        for source,name in [(ROOT/'config/FA23-BCS-119.json','FA23-BCS-119.json'),(ROOT/'split.py','split.py'),
                            (ROOT/'kaggle/ddp_worker.py','ddp_worker.py'),(ROOT/'kaggle/train.py','training_helpers.py')]:
            shutil.copy2(source,tools/name)
        create_or_version(tools,reference,'DDP performance helpers',settings,allow_create=True)
        sources=[config['dataset'],reference]
    identifier=settings['kaggle_username']+('/fa23-bcs-119-ddp-profile' if args.ddp else '/fa23-bcs-119-performance-profile')
    metadata={'id':identifier,'title':'FA23 BCS 119 DDP Profile' if args.ddp else 'FA23 BCS 119 Performance Profile','code_file':filename,
              'language':'python','kernel_type':'script','is_private':True,'enable_gpu':True,
              'enable_internet':True,'machine_shape':'NvidiaTeslaT4',
              'dataset_sources':sources,
              'competition_sources':[],'kernel_sources':[]}
    (code/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    pushed=command(['kaggle','kernels','push','-p',code,'--accelerator','NvidiaTeslaT4'])
    reference=submitted_kernel_reference(pushed.stdout,identifier)
    (folder/'submission.json').write_text(json.dumps({'reference':reference},indent=2)+'\n')
    download_when_finished(settings,reference,out)
    profile=json.loads((out/'performance-profile.json').read_text())
    print(json.dumps(profile,indent=2),flush=True)
    if args.train_candidate:
        train_candidate(settings,config,folder,profile)


if __name__=='__main__':
    try:
        main()
    except WaitExpired as exc:
        print(str(exc),file=sys.stderr,flush=True)
        raise SystemExit(2)
