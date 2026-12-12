"""A fresh initial release must not silently replace a graded or better model."""
import unittest

from scripts.release_initial import validate_initial


def values():
    baseline={'accuracy':.85,'model_version':'old-initial','trained_on_batch':'none'}
    candidate={'accuracy':.86,'model_version':'fresh-initial','trained_on_batch':'none',
               'epochs':18,'training_images':70700,'test_images':20200,'gpus':2,'train_minutes':60}
    return candidate,baseline


class InitialReleaseTests(unittest.TestCase):
    def test_valid_measured_initial_candidate_is_eligible(self):
        candidate,baseline=values()
        validate_initial(candidate,baseline,'old-initial')

    def test_lower_accuracy_requires_explicit_review(self):
        candidate,baseline=values();candidate['accuracy']=.84
        with self.assertRaisesRegex(ValueError,'lower accuracy'):
            validate_initial(candidate,baseline,'old-initial')
        validate_initial(candidate,baseline,'old-initial',allow_lower=True)

    def test_changed_or_retrained_baseline_cannot_be_overwritten(self):
        for field,value in [('model_version','grader-build'),('trained_on_batch','batch_01')]:
            candidate,baseline=values();baseline[field]=value
            with self.assertRaisesRegex(ValueError,'live baseline changed'):
                validate_initial(candidate,baseline,'old-initial')

    def test_retraining_or_out_of_range_time_cannot_masquerade_as_new_initial(self):
        for field,value in [('epochs',5),('trained_on_batch','batch_01'),('train_minutes',229.38),
                            ('train_minutes',20),('training_images',31000),('model_version','old-initial')]:
            candidate,baseline=values();candidate[field]=value
            with self.assertRaises(ValueError):
                validate_initial(candidate,baseline,'old-initial')


if __name__=='__main__':
    unittest.main()
