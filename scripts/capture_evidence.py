"""Capture real browser pages for the report; never substitute page content."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--browser',type=Path)
    parser.add_argument('--selector')
    parser.add_argument('--scroll-selector')
    parser.add_argument('--text')
    parser.add_argument('--full-page',action='store_true')
    parser.add_argument('--pretty-json',action='store_true',help='Use Chrome native JSON pretty-print keyboard control')
    parser.add_argument('--upload-image',type=Path,help='Submit a real demo image through the live app before capturing')
    parser.add_argument('--width',type=int,default=1440)
    parser.add_argument('--height',type=int,default=1000)
    parser.add_argument('--jenkins-auth-origin')
    args=parser.parse_args()
    origin=args.jenkins_auth_origin
    authorization=None
    if origin:
        parsed=urlsplit(origin)
        if parsed.hostname not in ('127.0.0.1','localhost'):
            parser.error('Authenticated Jenkins screenshots must use a loopback connection')
        username=os.environ['JENKINS_REPORT_USER']
        token=os.environ['JENKINS_REPORT_TOKEN']
        authorization='Basic '+base64.b64encode((username+':'+token).encode()).decode()
    browser_path=args.browser
    if browser_path is None and os.name=='nt':
        choices=[Path(r'C:\Program Files\Google\Chrome\Application\chrome.exe'),Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')]
        browser_path=next((path for path in choices if path.exists()),None)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as playwright:
        options={'headless':True}
        if browser_path:
            options['executable_path']=str(browser_path)
        browser=playwright.chromium.launch(**options)
        context=browser.new_context(viewport={'width':args.width,'height':args.height},device_scale_factor=1)
        if authorization:
            def route_request(route):
                request=route.request
                parsed=urlsplit(request.url)
                request_origin=parsed.scheme+'://'+parsed.netloc
                headers=dict(request.headers)
                headers.pop('authorization',None)
                if request_origin==origin.rstrip('/'):
                    headers['authorization']=authorization
                route.continue_(headers=headers)
            context.route('**/*',route_request)
        page=context.new_page()
        response=page.goto(args.url,wait_until='domcontentloaded',timeout=60000)
        if response is None or response.status>=400:
            raise RuntimeError('Evidence page returned an error; no screenshot was saved')
        if origin and '/login' in urlsplit(page.url).path:
            raise RuntimeError('Authenticated evidence page redirected to login; no screenshot saved')
        page.evaluate('document.fonts.ready')
        page.wait_for_timeout(1200)
        prediction=None
        if args.upload_image:
            page.locator('input[type=file]').set_input_files(str(args.upload_image.resolve()))
            with page.expect_response(lambda response: response.url.endswith('/predict') and response.request.method=='POST',timeout=60000) as request:
                page.get_by_role('button',name='Identify food').click()
            response=request.value
            if response.status!=200:
                raise RuntimeError('The real demo prediction failed; no success screenshot saved')
            prediction=response.json()
            page.wait_for_function("!document.querySelector('#submit').disabled")
        if args.pretty_json:
            page.keyboard.press('Tab')
            page.keyboard.press('Space')
            page.wait_for_timeout(300)
            if '\n' not in page.locator('pre').inner_text():
                raise RuntimeError('The browser JSON formatter did not activate')
        if args.text:
            found=page.evaluate("""needle => {
                const walker=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
                let node;
                while(node=walker.nextNode()) {
                    const index=node.textContent.indexOf(needle);
                    if(index>=0 && node.parentElement.getBoundingClientRect().height>0) {
                        const range=document.createRange();
                        range.setStart(node,index);range.setEnd(node,index+needle.length);
                        window.scrollTo(0,Math.max(0,range.getBoundingClientRect().top+window.scrollY-window.innerHeight/2));
                        return true;
                    }
                }
                return false;
            }""",args.text)
            if not found:
                raise RuntimeError('Required evidence text is absent from the actual page')
        if args.scroll_selector:
            page.locator(args.scroll_selector).first.evaluate("el => el.parentElement.scrollIntoView({block:'center'})")
        if args.selector:
            page.locator(args.selector).first.screenshot(path=str(args.output))
        else:
            page.screenshot(path=str(args.output),full_page=args.full_page)
        metadata={'requested_url':args.url,'actual_url':page.url,'title':page.title(),
                  'captured_utc':datetime.now(timezone.utc).isoformat(),'selector':args.selector,
                  'sha256':hashlib.sha256(args.output.read_bytes()).hexdigest()}
        if prediction is not None:
            metadata['prediction_response']=prediction
            metadata['upload_sha256']=hashlib.sha256(args.upload_image.read_bytes()).hexdigest()
        args.output.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
        browser.close()
    print('Captured real page:',args.output)


if __name__=='__main__':
    main()
