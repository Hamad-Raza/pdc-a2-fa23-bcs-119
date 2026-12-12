"""Capture the actual Jenkins configuration using a short-lived loopback token."""
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    origin = 'http://127.0.0.1:8080'
    output = Path('/var/lib/jenkins/pdc-a2-report-evidence')
    output.mkdir(exist_ok=True)
    user = os.environ['JENKINS_REPORT_USER']
    token = os.environ.pop('JENKINS_REPORT_TOKEN')
    auth = 'Basic ' + base64.b64encode((user + ':' + token).encode()).decode()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={'width': 1280, 'height': 600})
        def route_request(route):
            from urllib.parse import urlsplit
            url = urlsplit(route.request.url)
            headers = dict(route.request.headers)
            headers.pop('authorization', None)
            if url.scheme + '://' + url.netloc == origin:
                headers['authorization'] = auth
            route.continue_(headers=headers)
        context.route('**/*', route_request)
        page = context.new_page()
        response = page.goto(origin + '/job/pdc-a2-fa23-bcs-119/configure', wait_until='domcontentloaded', timeout=45000)
        if not response or response.status != 200 or '/login' in page.url:
            raise RuntimeError('Cannot authenticate to the real job configuration')
        page.wait_for_timeout(2000)
        captures = [
            ('jenkins-scm', page.locator('input[value="https://github.com/Hamad-Raza/pdc-a2-fa23-bcs-119.git"]')),
            ('jenkins-trigger', page.get_by_text('GitHub hook trigger for GITScm polling', exact=False)),
            ('jenkins-build-step', page.locator('textarea').filter(has_text='jenkins-build.sh')),
        ]
        for name, locator in captures:
            if not locator.count() and name == 'jenkins-build-step':
                locator = page.locator('textarea[name="command"]')
            element = locator.first
            element.wait_for(state='attached', timeout=10000)
            element.evaluate("""el => {
                let target = el;
                while (target.parentElement && target.getBoundingClientRect().height < 25)
                    target = target.parentElement;
                window.scrollTo(0, Math.max(0, target.getBoundingClientRect().top + window.scrollY - 150));
            }""")
            page.wait_for_timeout(500)
            file = output / (name + '.png')
            page.screenshot(path=str(file))
            file.with_suffix('.json').write_text(json.dumps({
                'requested_url': origin + '/job/pdc-a2-fa23-bcs-119/configure',
                'actual_url': page.url, 'title': page.title(),
                'captured_utc': datetime.now(timezone.utc).isoformat(),
                'sha256': hashlib.sha256(file.read_bytes()).hexdigest(),
            }, indent=2) + '\n')
            print('Captured actual configuration:', name, flush=True)
        browser.close()


if __name__ == '__main__':
    main()
