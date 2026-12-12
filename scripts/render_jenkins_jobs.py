"""Generate disabled Freestyle jobs containing credential IDs, never secret values."""
import argparse
from pathlib import Path
import shlex
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
JOB_NAME = "pdc-a2-fa23-bcs-119"
REPO_URL = "https://github.com/Hamad-Raza/pdc-a2-fa23-bcs-119.git"


def element(parent, tag, text=None, **attributes):
    child = ET.SubElement(parent, tag, attributes)
    if text is not None:
        child.text = str(text)
    return child


def build_job(initial=False):
    project = ET.Element("project")
    element(project, "actions")
    purpose = "Initial two-GPU Food-101 training from the uploaded project workspace." if initial else "Retrain on a new GitHub batch and deploy only if test accuracy improves."
    element(project, "description", purpose + " Add kaggle-token and dockerhub-token credentials before enabling. Shared flock serializes Kaggle runs.")
    element(project, "keepDependencies", "false")
    properties = element(project, "properties")
    discarder = element(properties, "jenkins.model.BuildDiscarderProperty")
    strategy = element(discarder, "strategy", **{"class": "hudson.tasks.LogRotator"})
    for name, value in (("daysToKeep", -1), ("numToKeep", 20), ("artifactDaysToKeep", -1), ("artifactNumToKeep", 10)):
        element(strategy, name, value)
    github = element(properties, "com.coravy.hudson.plugins.github.GithubProjectProperty", plugin="github")
    element(github, "projectUrl", REPO_URL.removesuffix(".git") + "/")
    if initial:
        element(project, "scm", **{"class": "hudson.scm.NullSCM"})
        element(project, "customWorkspace", "/var/lib/jenkins/workspace/" + JOB_NAME + "-bootstrap")
    else:
        scm = element(project, "scm", **{"class": "hudson.plugins.git.GitSCM", "plugin": "git"})
        element(scm, "configVersion", 2)
        remotes = element(scm, "userRemoteConfigs")
        remote = element(remotes, "hudson.plugins.git.UserRemoteConfig")
        element(remote, "url", REPO_URL)
        branches = element(scm, "branches")
        branch = element(branches, "hudson.plugins.git.BranchSpec")
        element(branch, "name", "*/main")
        element(scm, "doGenerateSubmoduleConfigurations", "false")
        element(scm, "submoduleCfg", **{"class": "empty-list"})
        element(scm, "extensions")
    for name, value in (("canRoam", "true"), ("disabled", "true"),
                        ("blockBuildWhenDownstreamBuilding", "false"), ("blockBuildWhenUpstreamBuilding", "false")):
        element(project, name, value)
    triggers = element(project, "triggers")
    if not initial:
        trigger = element(triggers, "com.cloudbees.jenkins.GitHubPushTrigger", plugin="github")
        element(trigger, "spec", "")
    element(project, "concurrentBuild", "false")
    builders = element(project, "builders")
    shell = element(builders, "hudson.tasks.Shell")
    script = "bootstrap-build.sh" if initial else "jenkins-build.sh"
    element(shell, "command", "#!/usr/bin/env bash\nset -eu\nexport CI_PYTHON=/opt/pdc-a2/venv/bin/python\nbash scripts/" + script + "\n")
    element(shell, "unstableReturn", 2)
    publishers = element(project, "publishers")
    archiver = element(publishers, "hudson.tasks.ArtifactArchiver")
    element(archiver, "artifacts", ".runtime/evidence-*/**")
    for name, value in (("allowEmptyArchive", "true"), ("onlyIfSuccessful", "false"),
                        ("fingerprint", "false"), ("defaultExcludes", "false"), ("caseSensitive", "true"), ("followSymlinks", "false")):
        element(archiver, name, value)
    wrappers = element(project, "buildWrappers")
    secrets = element(wrappers, "org.jenkinsci.plugins.credentialsbinding.impl.SecretBuildWrapper", plugin="credentials-binding")
    bindings = element(secrets, "bindings")
    for identifier, variable in (("kaggle-token", "KAGGLE_API_TOKEN"), ("dockerhub-token", "DOCKERHUB_TOKEN")):
        binding = element(bindings, "org.jenkinsci.plugins.credentialsbinding.impl.StringBinding")
        element(binding, "credentialsId", identifier)
        element(binding, "variable", variable)
    ET.indent(project, space="  ")
    return ET.tostring(project, encoding="utf-8", xml_declaration=True)


def build_verification_job():
    project = ET.fromstring(build_job(False))
    project.find('description').text = 'CPU-only Kaggle HTTP verification on 200 personal test images; reports measured rubric checks without downloading Food-101 to EC2.'
    project.find('triggers').clear()
    project.find('builders/hudson.tasks.Shell/command').text = '#!/usr/bin/env bash\nset -eu\nexport PATH="/opt/pdc-a2/venv/bin:$PATH"\nexec flock /var/lib/jenkins/pdc-a2-kaggle.lock /opt/pdc-a2/venv/bin/python scripts/check_serving.py\n'
    project.find('publishers/hudson.tasks.ArtifactArchiver/artifacts').text = '.runtime/serving-check-*/**'
    bindings = project.find('buildWrappers/org.jenkinsci.plugins.credentialsbinding.impl.SecretBuildWrapper/bindings')
    for binding in list(bindings):
        if binding.findtext('variable') == 'DOCKERHUB_TOKEN':
            bindings.remove(binding)
    ET.indent(project, space='  ')
    return ET.tostring(project, encoding='utf-8', xml_declaration=True)


def build_profile_job():
    project = ET.fromstring(build_verification_job())
    project.find('description').text = 'Measures T4 x2 performance on personal training IDs; if estimates fit with margin, trains an isolated fresh initial candidate. Does not change the live app, Docker tags, production checkpoint or reported training time.'
    project.find('builders/hudson.tasks.Shell/command').text = '#!/usr/bin/env bash\nset -eu\nexport PATH="/opt/pdc-a2/venv/bin:$PATH"\nexec flock /var/lib/jenkins/pdc-a2-kaggle.lock /opt/pdc-a2/venv/bin/python scripts/profile_training.py --ddp --train-candidate\n'
    project.find('publishers/hudson.tasks.ArtifactArchiver/artifacts').text = '.runtime/performance-*/**'
    ET.indent(project, space='  ')
    return ET.tostring(project, encoding='utf-8', xml_declaration=True)


def build_initial_release_job(candidate,deadline,expected_version,allow_lower=False):
    """Generate only on an explicit call after a real candidate is available."""
    project=ET.fromstring(build_job(False))
    project.find('description').text='One-time pre-grading release of a separately measured initial baseline. Version, time, quality and deadline guards run before deployment. No push trigger.'
    project.find('triggers').clear()
    arguments=['/opt/pdc-a2/venv/bin/python','scripts/release_initial.py',
               '--candidate',str(candidate),'--before',deadline,'--expected-version',expected_version]
    if allow_lower:
        arguments.append('--allow-lower-accuracy')
    project.find('builders/hudson.tasks.Shell/command').text='#!/usr/bin/env bash\nset -eu\nexport PATH="/opt/pdc-a2/venv/bin:$PATH"\nexec flock /var/lib/jenkins/pdc-a2-kaggle.lock '+shlex.join(arguments)+'\n'
    project.find('publishers/hudson.tasks.ArtifactArchiver/artifacts').text='.runtime/release-evidence-*/**'
    ET.indent(project,space='  ')
    return ET.tostring(project,encoding='utf-8',xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".runtime/jenkins-jobs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for initial in (False, True):
        name = JOB_NAME + ("-bootstrap" if initial else "")
        output = args.output / (name + ".xml")
        output.write_bytes(build_job(initial) + b"\n")
        print(output)
    output=args.output/(JOB_NAME+'-verify.xml')
    output.write_bytes(build_verification_job()+b'\n')
    print(output)
    output=args.output/(JOB_NAME+'-profile.xml')
    output.write_bytes(build_profile_job()+b'\n')
    print(output)


if __name__ == "__main__":
    main()
