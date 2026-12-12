#!/usr/bin/env bash
# Run on a fresh Ubuntu 24.04 EC2 instance: sudo bash scripts/setup-ubuntu.sh
# Optional --grant-jenkins-docker gives Jenkins root-equivalent Docker access.
set -euo pipefail
grant_jenkins_docker=false
case "${1:-}" in
    '') ;;
    --grant-jenkins-docker) grant_jenkins_docker=true ;;
    *) printf '%s\n' 'Usage: sudo bash scripts/setup-ubuntu.sh [--grant-jenkins-docker]' >&2; exit 1 ;;
esac
if [ "$(id -u)" -ne 0 ]; then
    printf '%s\n' 'Run this script with sudo.' >&2
    exit 1
fi
. /etc/os-release
if [ "$ID" != ubuntu ] || [ "$VERSION_ID" != 24.04 ]; then
    printf '%s\n' 'This setup targets Ubuntu 24.04 LTS. Review it before using another OS.' >&2
    exit 1
fi
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y ca-certificates curl git python3 python3-venv docker.io docker-buildx fontconfig openjdk-21-jre
install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key -o /etc/apt/keyrings/jenkins-keyring.asc
printf '%s\n' 'deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/' > /etc/apt/sources.list.d/jenkins.list
apt-get update
apt-get install -y jenkins
if [ "$grant_jenkins_docker" = true ]; then
    usermod -aG docker jenkins
fi
install -d -m 0755 /opt/pdc-a2
python3 -m venv /opt/pdc-a2/venv
/opt/pdc-a2/venv/bin/python -m pip install --disable-pip-version-check kaggle==2.2.5 'six>=1.16,<2'
systemctl enable --now docker
systemctl enable jenkins
systemctl restart jenkins
printf '%s\n' 'Server packages are ready. Open http://PUBLIC_IP:8080 and complete the Jenkins setup wizard.'
printf '%s\n' 'Read the initial password privately with: sudo cat /var/lib/jenkins/secrets/initialAdminPassword'
printf '%s\n' 'For the Jenkins shell build step, set CI_PYTHON=/opt/pdc-a2/venv/bin/python.'
if [ "$grant_jenkins_docker" = false ]; then
    printf '%s\n' 'Jenkins Docker access was not granted. The automatic pipeline needs this separately approved privilege.'
fi
