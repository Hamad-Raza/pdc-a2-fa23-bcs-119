"""Safety checks for deciding whether another expensive full GPU run is justified."""
import unittest
from pathlib import Path
import subprocess
import sys

from scripts.profile_training import select_candidate_profile


def profile(single_ok=True,minutes=55):
    single={'optimized':True,'gpus':1,'batch_size':128}
    if not single_ok:
        single['error']='CUDA out of memory'
    return {'cache_seconds':0,'sample_size':8192,'measurements':[
        single,{'optimized':True,'gpus':2,'batch_size':128,
                'projected_18_epoch_training_minutes_excluding_cache_and_evaluation':minutes}]}


class ProfileSafetyTests(unittest.TestCase):
    def test_standalone_entrypoint_does_not_shadow_standard_profiler(self):
        folder=Path(__file__).resolve().parents[1]/'kaggle/profile'
        subprocess.run([sys.executable,'-c','import sys; sys.path.insert(0,sys.argv[1]); import cProfile',str(folder)],
                       check=True,capture_output=True,text=True)

    def test_candidate_requires_batch_to_fit_both_gpu_benchmarks(self):
        self.assertIsNone(select_candidate_profile(profile(single_ok=False)))

    def test_full_run_is_not_launched_outside_buffered_time_range(self):
        for minutes in [10,30,90,200]:
            self.assertIsNone(select_candidate_profile(profile(minutes=minutes)))

    def test_eligible_estimate_is_labeled_and_keeps_measured_batch_size(self):
        estimate,measurement=select_candidate_profile(profile())
        self.assertEqual(estimate,60)
        self.assertEqual(measurement['batch_size'],128)


if __name__=='__main__':
    unittest.main()
