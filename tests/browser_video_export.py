"""Check the export UI against deterministic HTTP responses; server on 8502."""
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]


# Chạy quy trình chính theo tham số được truyền vào.
def main():
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(channel='chrome',headless=True)
        page=browser.new_page(viewport={'width':1440,'height':1000})
        errors=[];requests=[]
        page.on('pageerror',lambda error:errors.append(str(error)))
        # No real inference or persistent analysis history is needed here.
        page.route('**/api/video-session',lambda route:route.fulfill(status=409,json={'detail':'Playback disabled for export test'}))
        page.route('**/api/live/warmup',lambda route:route.fulfill(json={'ready':True}))
        # Giả lập API bắt đầu xuất video.
        def start(route):
            requests.append(route.request.post_data_buffer)
            route.fulfill(json={'id':'export-fixture','analysis_run_id':'fixture'})
        page.route('**/api/video',start)
        page.route('**/api/video/export-fixture',lambda route:route.fulfill(json={
            'id':'export-fixture','analysis_run_id':'fixture','state':'complete','error':None,
            'progress':{'frames':180,'duration':6.,'timeline':[
                {'start_seconds':0,'end_seconds':5,'branch':'original','class_name':'lion','confidence':90,'classified_frames':10,'abstained_frames':0},
                {'start_seconds':5,'end_seconds':10,'branch':'processed','class_name':'tiger','confidence':80,'classified_frames':2,'abstained_frames':0}]}}))
        page.goto('http://127.0.0.1:8502',wait_until='domcontentloaded')
        page.locator('[data-page=video]').click()
        page.locator('#video-input').set_input_files(str(ROOT/'web/samples/lion-video.mp4'))
        page.locator('#video-controls [data-key=brightness]').fill('20')
        page.locator('#video-export-start').click()
        page.wait_for_function("document.querySelector('#video-export-status').textContent.includes('Đã xuất')")
        assert page.locator('#video-export-download').get_attribute('href')=='/api/video/export-fixture/download'
        assert 'lion' in page.locator('#video-export-timeline').inner_text()
        assert 'tiger' in page.locator('#video-export-timeline').inner_text()
        # Last interval is capped at the actual duration, not an invented 10s.
        assert page.locator('#video-export-timeline tbody tr').nth(1).locator('td').nth(1).inner_text()=='6'
        assert b'"brightness":20' in requests[0]
        assert b'name="classify"\r\n\r\ntrue' in requests[0]
        assert not errors,errors
        out=ROOT/'results/submission_review';out.mkdir(parents=True,exist_ok=True)
        page.locator('#video-export-start').scroll_into_view_if_needed()
        page.screenshot(path=str(out/'video-export.png'))
        browser.close()
        print('Export controls, filter payload, MP4/JSON links and 5-second timeline passed; HTTP inference mocked.')


if __name__=='__main__':main()
