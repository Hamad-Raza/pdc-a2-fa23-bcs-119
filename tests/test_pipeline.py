import json
import base64
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from app.artifact import sha256, validate_artifact, validate_metrics
from scripts import pipeline
from split import split


def metrics(accuracy=0.8):
    return dict(accuracy=accuracy, model_version="build-17", trained_on_batch="batch_01",
                gpus=2, train_minutes=58.4, student_id="FA23-BCS-119")


class FakeClock:
    def __init__(self):
        self.now = 0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class PipelineTests(unittest.TestCase):
    def test_source_only_preflight_stops_before_gpu_work(self):
        with patch.object(pipeline.sys,'argv',['pipeline.py','batch-check']), \
             patch.object(pipeline,'latest_batch',return_value=None), \
             patch.object(pipeline,'verify_services') as services, \
             patch.object(pipeline,'run') as run:
            with self.assertRaises(SystemExit) as outcome:
                pipeline.main()
        self.assertEqual(outcome.exception.code,3)
        services.assert_not_called()
        run.assert_not_called()

    def test_batch_preflight_allows_locking_without_starting_training_itself(self):
        with patch.object(pipeline.sys,'argv',['pipeline.py','batch-check']), \
             patch.object(pipeline,'latest_batch',return_value=Path('data/batch_01.csv')), \
             patch.object(pipeline,'run') as run:
            pipeline.main()
        run.assert_not_called()

    def test_status_request_timeout_is_retried_without_failing_gpu_run(self):
        clock = FakeClock()
        with patch.object(pipeline, 'command', side_effect=[
            pipeline.subprocess.TimeoutExpired('kaggle',1800),
            SimpleNamespace(returncode=0,stdout='complete'),
        ]) as cli:
            pipeline.wait_for_kaggle('kernels','owner/kernel/1',runner=cli,
                                    clock=clock.clock,sleep=clock.sleep,interval=60)
        self.assertEqual(cli.call_count,2)
        self.assertEqual(clock.now,60)

    def test_resuming_a_submitted_run_does_not_submit_another_gpu_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'config').mkdir()
            (root/'.runtime').mkdir()
            (root/'config/deployment.json').write_text(json.dumps({"kaggle_username":"tester"}))
            state={"reference":"tester/food-101-training/1", "run_config":{"run_id":"a"*32,"model_version":"build-initial-4"}, "initial":True,"batch":None}
            pending=root/'.runtime/pending-run.json'
            pending.write_text(json.dumps(state))
            with patch.object(pipeline,"ROOT",root), patch.object(pipeline,"verify_services"), \
                 patch.object(pipeline,"finish_training") as finish, patch.object(pipeline,"command") as cli:
                pipeline.resume()
            finish.assert_called_once()
            cli.assert_not_called()
            self.assertFalse(pending.exists())

    def test_pending_run_is_retained_after_a_recoverable_controller_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'config').mkdir()
            (root/'.runtime').mkdir()
            (root/'config/deployment.json').write_text(json.dumps({"kaggle_username":"tester"}))
            state={"reference":"tester/food-101-training/1", "run_config":{"run_id":"a"*32,"model_version":"build-initial-4"},"initial":True,"batch":None}
            pending=root/'.runtime/pending-run.json'
            pending.write_text(json.dumps(state))
            with patch.object(pipeline,"ROOT",root), patch.object(pipeline,"verify_services"), \
                 patch.object(pipeline,"finish_training",side_effect=RuntimeError('download temporarily unavailable')):
                with self.assertRaises(RuntimeError):
                    pipeline.resume()
            self.assertTrue(pending.exists())

    def test_polling_uses_the_notebook_url_returned_by_kaggle(self):
        output = 'Kernel version 1 successfully pushed. Please check progress at https://www.kaggle.com/code/tester/food-101-training'
        self.assertEqual(pipeline.submitted_kernel_reference(output,'tester/food101-training'), 'tester/food-101-training/1')
        with self.assertRaises(ValueError):
            pipeline.submitted_kernel_reference(output, 'otheruser/food101-training')
        with self.assertRaises(RuntimeError):
            pipeline.submitted_kernel_reference('Kernel push error', 'tester/food101-training')

    def test_missing_private_dataset_is_created_without_status_probe(self):
        settings = {"kaggle_username":"tester", "kaggle_wait_seconds":43200, "poll_seconds":60}
        with patch.object(pipeline, "owned_dataset_refs", return_value=set()), \
             patch.object(pipeline, "command") as cli, patch.object(pipeline, "wait_for_kaggle") as wait:
            pipeline.create_or_version(Path('batch'), 'tester/private-batch', 'initial', settings, allow_create=True)
        self.assertEqual(cli.call_args.args[0][:3], ['kaggle','datasets','create'])
        self.assertNotIn('--public', cli.call_args.args[0])
        self.assertEqual(cli.call_count, 1)
        wait.assert_called_once()

    def test_existing_private_dataset_gets_a_new_version(self):
        settings = {"kaggle_username":"tester", "kaggle_wait_seconds":43200, "poll_seconds":60}
        with patch.object(pipeline, "owned_dataset_refs", return_value={'tester/private-batch'}), \
             patch.object(pipeline, "command", return_value=SimpleNamespace(returncode=0,stdout='ready')) as cli, \
             patch.object(pipeline, "wait_for_kaggle"):
            pipeline.create_or_version(Path('batch'), 'tester/private-batch', 'batch_01', settings, allow_create=True)
        self.assertEqual(cli.call_args.args[0][:3], ['kaggle','datasets','version'])

    def test_wrong_kaggle_account_cannot_create_datasets(self):
        response = SimpleNamespace(returncode=0, stdout=json.dumps({"username":"otheruser","datasets":[]}))
        with patch.object(pipeline, "command", return_value=response):
            with self.assertRaisesRegex(RuntimeError, 'does not match'):
                pipeline.owned_dataset_refs('tester')

    def test_both_credentials_are_checked_when_one_is_invalid(self):
        with patch.object(pipeline, "verify_dockerhub_access", side_effect=RuntimeError('Docker token rejected')), \
             patch.object(pipeline, "command", return_value=SimpleNamespace(returncode=1, stdout='')) as cli:
            with self.assertRaises(RuntimeError) as caught:
                pipeline.verify_services({"dockerhub_username": "tester"})
        self.assertIn('Docker token rejected', str(caught.exception))
        self.assertIn('Kaggle credential check failed', str(caught.exception))
        cli.assert_called_once()

    def test_registry_requires_push_permission_before_gpu_training(self):
        settings = {"dockerhub_username": "tester"}
        for actions, accepted in ((["pull"], False), (["pull", "push"], True)):
            claims = {"access": [{"type": "repository", "name": "tester/fa23-bcs-119-food101", "actions": actions}]}
            payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
            response = json.dumps({"token": "header." + payload + ".signature"}).encode()
            with patch.dict(pipeline.os.environ, DOCKERHUB_TOKEN="synthetic-test-token"), \
                 patch.object(pipeline.urllib.request, "urlopen", return_value=BytesIO(response)):
                if accepted:
                    pipeline.verify_dockerhub_access(settings)
                else:
                    with self.assertRaisesRegex(RuntimeError, "read/write"):
                        pipeline.verify_dockerhub_access(settings)

    def test_invalid_registry_token_is_redacted(self):
        error = pipeline.urllib.error.HTTPError('https://auth.docker.io/token', 401, 'unauthorized', {}, None)
        with patch.dict(pipeline.os.environ, DOCKERHUB_TOKEN="synthetic-test-token"), \
             patch.object(pipeline.urllib.request, "urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, 'HTTP 401') as caught:
                pipeline.verify_dockerhub_access({"dockerhub_username": "tester"})
        self.assertNotIn('synthetic-test-token', str(caught.exception))

    def test_bootstrap_and_batch_jobs_use_distinct_versions(self):
        self.assertEqual(pipeline.model_version("1", initial=True), "build-initial-1")
        self.assertEqual(pipeline.model_version("1"), "build-1")
        self.assertNotEqual(pipeline.model_version("1", initial=True), pipeline.model_version("1"))
        for invalid in ("1/2", "latest;command", "build number"):
            with self.assertRaises(ValueError):
                pipeline.model_version(invalid)

    def deployment_fixture(self, root):
        output = root / "output"
        output.mkdir()
        (output / "model.pt").write_bytes(b"candidate model")
        (output / "metrics.json").write_text(json.dumps(metrics(.81)))
        settings = dict(dockerhub_username="tester", container_name="test-app", app_port=8000,
                        kaggle_username="tester", checkpoint_dataset_slug="test-checkpoint")
        return output, settings

    def test_accepted_deployment_publishes_both_tags_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, settings = self.deployment_fixture(root)
            calls = []
            def runner(args, **kwargs):
                calls.append([str(a) for a in args])
                return SimpleNamespace(returncode=0, stdout="previous-image" if "inspect" in args else "")
            with patch.object(pipeline, "ROOT", root), patch.object(pipeline, "command", side_effect=runner), \
                 patch.object(pipeline, "wait_for_app"), patch.object(pipeline, "create_or_version") as promote, \
                 patch.dict(pipeline.os.environ, DOCKERHUB_TOKEN="test-token-never-used-on-network"):
                pipeline.deploy(output, metrics(.81), settings, root)
            pushed = [args[-1] for args in calls if args[:2] == ["docker", "push"]]
            self.assertEqual(pushed, ["tester/fa23-bcs-119-food101:build-17", "tester/fa23-bcs-119-food101:latest"])
            promote.assert_called_once()
            self.assertEqual((root / "checkpoint/model.pt").read_bytes(), b"candidate model")

    def test_failed_candidate_health_preserves_live_app_and_registry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, settings = self.deployment_fixture(root)
            with patch.object(pipeline, "ROOT", root), patch.object(pipeline, "command", return_value=SimpleNamespace(returncode=0, stdout="")) as runner, \
                 patch.object(pipeline, "wait_for_app", side_effect=RuntimeError("not healthy")), \
                 patch.object(pipeline, "create_or_version") as promote:
                with self.assertRaisesRegex(RuntimeError, "not healthy"):
                    pipeline.deploy(output, metrics(.81), settings, root)
            calls = [[str(a) for a in call.args[0]] for call in runner.call_args_list]
            self.assertFalse(any(args[:2] == ["docker", "push"] for args in calls))
            self.assertNotIn(["docker", "rm", "-f", "test-app"], calls)
            promote.assert_not_called()

    def test_failed_replacement_attempts_previous_image_rollback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, settings = self.deployment_fixture(root)
            def runner(args, **kwargs):
                return SimpleNamespace(returncode=0, stdout="previous-image-id" if "inspect" in args else "")
            with patch.object(pipeline, "ROOT", root), patch.object(pipeline, "command", side_effect=runner) as commands, \
                 patch.object(pipeline, "wait_for_app", side_effect=[None, RuntimeError("replacement failed")]), \
                 patch.object(pipeline, "create_or_version") as promote, \
                 patch.dict(pipeline.os.environ, DOCKERHUB_TOKEN="test-token-never-used-on-network"):
                with self.assertRaisesRegex(RuntimeError, "replacement failed"):
                    pipeline.deploy(output, metrics(.81), settings, root)
            runs = [call.args[0] for call in commands.call_args_list if call.args[0][:2] == ["docker", "run"]]
            self.assertEqual(runs[-1][-1], "previous-image-id")
            promote.assert_not_called()

    def test_queue_then_running_then_complete(self):
        clock = FakeClock()
        states = iter(["queued", "running", "complete"])
        def runner(*args, **kwargs):
            return SimpleNamespace(returncode=0, stdout=f'owner/kernel has status "{next(states)}"')
        pipeline.wait_for_kaggle("kernels", "owner/kernel/7", runner=runner,
                                 clock=clock.clock, sleep=clock.sleep)
        self.assertEqual(clock.now, 120)

    def test_network_failure_does_not_fail_training(self):
        clock = FakeClock()
        results = iter([SimpleNamespace(returncode=1, stdout="temporary outage"),
                        SimpleNamespace(returncode=0, stdout='has status "complete"')])
        pipeline.wait_for_kaggle("kernels", "owner/kernel", runner=lambda *a, **k: next(results),
                                 clock=clock.clock, sleep=clock.sleep)
        self.assertEqual(clock.now, 60)

    def test_full_twelve_hour_queue_is_not_a_training_error(self):
        clock = FakeClock()
        with self.assertRaises(pipeline.WaitExpired):
            pipeline.wait_for_kaggle("kernels", "owner/kernel", seconds=43200, interval=3600,
                runner=lambda *a, **k: SimpleNamespace(returncode=0, stdout='has status "queued"'),
                clock=clock.clock, sleep=clock.sleep)
        self.assertEqual(clock.now, 43200)

    def test_explicit_kaggle_error_fails(self):
        with self.assertRaisesRegex(RuntimeError, "reports error"):
            pipeline.wait_for_kaggle("kernels", "owner/kernel", runner=lambda *a, **k:
                SimpleNamespace(returncode=0, stdout='has status "error"'))

    def test_status_formats(self):
        for output in ('owner/k has status "KernelWorkerStatus.COMPLETE"', '{"status":"complete"}', 'complete'):
            self.assertEqual(pipeline.status_value(output), "complete")

    def test_gate_requires_strict_improvement(self):
        self.assertTrue(pipeline.should_deploy(metrics(.81), metrics(.8)))
        self.assertFalse(pipeline.should_deploy(metrics(.8), metrics(.8)))
        self.assertFalse(pipeline.should_deploy(metrics(.79), metrics(.8)))
        self.assertTrue(pipeline.should_deploy(metrics(.7), None))

    def test_invalid_accuracy_cannot_pass_gate(self):
        for accuracy in (float("nan"), float("inf"), 81, -.1, True):
            with self.assertRaises(ValueError):
                pipeline.should_deploy(metrics(accuracy), None)

    def test_wrong_student_is_rejected(self):
        candidate = metrics()
        candidate["student_id"] = "FA23-BCS-001"
        with self.assertRaises(ValueError):
            validate_metrics(candidate)

    def test_artifact_hash_prevents_mismatched_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "model.pt").write_bytes(b"first model")
            candidate = metrics()
            candidate["model_sha256"] = sha256(folder / "model.pt")
            (folder / "metrics.json").write_text(json.dumps(candidate))
            self.assertEqual(validate_artifact(folder)["accuracy"], .8)
            (folder / "model.pt").write_bytes(b"other model")
            with self.assertRaises(ValueError):
                validate_artifact(folder)

    def test_no_batch_is_a_noop_without_configuration(self):
        with patch.object(pipeline, "latest_batch", return_value=None), patch.object(pipeline, "deploy") as deploy:
            pipeline.run()
        deploy.assert_not_called()

    def test_rejected_run_never_deploys_or_updates_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            (root / "kaggle").mkdir()
            (root / "data").mkdir()
            settings = json.loads((pipeline.ROOT / "config/deployment.example.json").read_text())
            settings.update(kaggle_username="tester", github_username="tester", dockerhub_username="tester",
                            app_url="http://example.test:8000")
            (root / "config/deployment.json").write_text(json.dumps(settings))
            (root / "config/FA23-BCS-119.json").write_text('{}')
            (root / "split.py").write_text('# instructor split')
            (root / "data/batch_01.csv").write_text('image_id,label\napple_pie/1,apple_pie\n')
            (root / "kaggle/kernel-metadata.json").write_text(json.dumps({"id":"tester/testkernel", "dataset_sources":[
                "dansbecker/food-101", "tester/"+settings["batch_dataset_slug"], "tester/"+settings["checkpoint_dataset_slug"]]}))
            calls = []
            def runner(args, **kwargs):
                calls.append([str(a) for a in args])
                out = ""
                if "--help" in args:
                    out = "--accelerator"
                elif "push" in args:
                    out = "Kernel version 4 successfully pushed."
                elif "output" in args:
                    output = Path(args[args.index("-p")+1])
                    config = json.loads(next((root / ".runtime").rglob("run.json")).read_text())
                    candidate = metrics(.79)
                    candidate.update(run_id=config["run_id"], model_version=config["model_version"])
                    (output / "model.pt").write_bytes(b"rejected candidate")
                    candidate["model_sha256"] = sha256(output / "model.pt")
                    (output / "metrics.json").write_text(json.dumps(candidate))
                return SimpleNamespace(returncode=0, stdout=out)
            with patch.object(pipeline, "ROOT", root), patch.object(pipeline, "latest_batch", return_value=Path("data/batch_01.csv")), \
                 patch.object(pipeline, "command", side_effect=runner), patch.object(pipeline, "wait_for_kaggle"), \
                 patch.object(pipeline, "verify_services"), \
                 patch.object(pipeline, "live_metrics", return_value=metrics(.8)), patch.object(pipeline, "deploy") as deploy:
                pipeline.run()
            deploy.assert_not_called()
            versions = [call for call in calls if "version" in call]
            self.assertEqual(len(versions), 1)  # batch dataset only; never checkpoint
            self.assertFalse((root / "artifacts").exists())


class SplitTests(unittest.TestCase):
    def test_personal_split_is_stratified_disjoint_and_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            meta = Path(directory) / "meta"
            meta.mkdir()
            classes = [f"class_{i:03d}" for i in range(101)]
            (meta / "classes.txt").write_text("\n".join(classes))
            for name, ids in (("train.txt", range(750)), ("test.txt", range(750, 1000))):
                (meta / name).write_text("\n".join(f"{c}/{i}" for c in classes for i in ids))
            with __import__('warnings').catch_warnings():
                __import__('warnings').simplefilter("ignore", ResourceWarning)  # original instructor script opens files directly
                train, test, reserved = split(2091700138, directory)
                again = split(2091700138, directory)
                different = split(2091700139, directory)
            self.assertEqual((len(train), len(test), len(reserved)), (70700, 20200, 10100))
            self.assertEqual((train, test, reserved), again)
            self.assertNotEqual(train, different[0])
            self.assertFalse(set(train) & set(test) or set(train) & set(reserved) or set(test) & set(reserved))
            for c in classes:
                self.assertEqual(sum(i.startswith(c + "/") for i in train), 700)


if __name__ == "__main__":
    unittest.main()
