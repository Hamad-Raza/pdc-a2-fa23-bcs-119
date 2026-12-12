"""Explicit pre-grading release of a genuinely retrained Part-I initial baseline."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.artifact import validate_artifact
from scripts.pipeline import deploy,live_metrics,verify_services


def validate_initial(metrics,baseline,expected_version,allow_lower=False):
    if baseline is None or baseline['model_version']!=expected_version or baseline['trained_on_batch']!='none':
        raise ValueError('The live baseline changed; refusing to overwrite a different or retrained model')
    if metrics['trained_on_batch']!='none' or not 15<=metrics['epochs']<=20:
        raise ValueError('A new initial baseline requires a real 15-20-epoch initial run')
    if metrics['model_version']==expected_version:
        raise ValueError('The new initial run must have its own distinct model version')
    if metrics['training_images']!=70700 or metrics['test_images']!=20200:
        raise ValueError('The candidate did not use the full personal split')
    if metrics['gpus']!=2 or not 30<=metrics['train_minutes']<=90 or metrics['accuracy']<.70:
        raise ValueError('The measured candidate does not meet the Part-I criteria')
    if metrics['accuracy']<baseline['accuracy'] and not allow_lower:
        raise ValueError('The new initial model has lower accuracy. Review the measured tradeoff before explicitly allowing replacement')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--expected-version',required=True)
    parser.add_argument('--before',required=True,help='ISO timestamp with timezone; never release after the pre-grading deadline')
    parser.add_argument('--allow-lower-accuracy',action='store_true')
    args=parser.parse_args()
    deadline=datetime.fromisoformat(args.before)
    if deadline.tzinfo is None or datetime.now(timezone.utc)>=deadline:
        raise ValueError('The pre-grading release window is closed or has no timezone')
    allowed=Path('/var/lib/jenkins/workspace/pdc-a2-fa23-bcs-119-profile/.runtime').resolve()
    candidate=args.candidate.resolve()
    if not candidate.is_relative_to(allowed):
        raise ValueError('Expected the actual isolated-profile candidate output directory')
    marker=ROOT/'.runtime/initial-release-completed.json'
    if marker.exists():
        raise ValueError('This one-time initial-baseline release already completed')
    checks=json.loads((candidate.parent/'initial-candidate-checks.json').read_text())
    metrics=validate_artifact(candidate)
    if not checks['passed'] or checks['model_version']!=metrics['model_version']:
        raise ValueError('The profile controller did not validate this initial candidate')
    settings=json.loads((ROOT/'config/deployment.json').read_text())
    baseline=live_metrics(settings['app_url'])
    validate_initial(metrics,baseline,args.expected_version,args.allow_lower_accuracy)
    verify_services(settings)
    evidence=ROOT/'.runtime'/('release-evidence-'+metrics['model_version'])
    evidence.mkdir(parents=True,exist_ok=False)
    (evidence/'before.json').write_text(json.dumps(baseline,indent=2)+'\n')
    (evidence/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print('Releasing a separate measured Part-I initial baseline before grading; this is not a five-epoch retrain.',flush=True)
    print('Previous and new measured initial times:',baseline['train_minutes'],metrics['train_minutes'],flush=True)
    with tempfile.TemporaryDirectory(prefix='initial-release-',dir=ROOT/'.runtime') as directory:
        deploy(candidate,metrics,settings,Path(directory))
    after=live_metrics(settings['app_url'])
    if any(after[key]!=metrics[key] for key in after):
        raise RuntimeError('The live metrics do not match the newly released initial model')
    result={'before':baseline,'after':after,'source':str(candidate),'new_initial_lineage':True,
            'note':'Earlier initial attempt retained; future retraining must preserve this new measured initial GPU count and duration.'}
    (evidence/'after.json').write_text(json.dumps(result,indent=2)+'\n')
    marker.write_text(json.dumps(result,indent=2)+'\n')
    print('New initial baseline released. Run another real batch and HTTP check before submitting.',flush=True)


if __name__=='__main__':
    main()
