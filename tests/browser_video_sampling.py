"""Exercise one-second sampling against a deliberately slow inference response.

Run with the local server on port 8502: python tests/browser_video_sampling.py
"""
import asyncio
import base64
import re
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]


# Chạy quy trình chính theo tham số được truyền vào.
async def main():
    image = 'data:image/jpeg;base64,' + base64.b64encode((ROOT/'web/samples/lion.jpg').read_bytes()).decode()
    positions = []
    errors = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel='chrome', headless=True)
        page = await browser.new_page(viewport={'width':1450,'height':1000})
        page.on('pageerror', lambda error: errors.append(str(error)))

        # Giả lập API suy luận chậm để kiểm tra hàng chờ frame.
        async def slow_prediction(route):
            body = route.request.post_data_buffer
            position = float(re.search(rb'name="position"\r\n\r\n([^\r]+)',body).group(1))
            positions.append(position)
            await asyncio.sleep(1.5)
            prediction = dict(class_name='lion',confidence=99.,status='classified',inference_ms=1500,detections=[],probabilities=[1.])
            await route.fulfill(json=dict(frame_seq=len(positions),video_time=position,frame_width=640,frame_height=360,
                                         original=prediction,classes=['lion'],original_image=image,original_raw=image,processed_image=image))

        await page.route('**/api/video-session/*/frame', slow_prediction)
        await page.goto('http://127.0.0.1:8502',wait_until='domcontentloaded')
        await page.locator('[data-page=video]').click()
        await page.wait_for_selector('#page-video .sample-button')
        await page.locator('#page-video .sample-button').first.click()
        await page.wait_for_function("document.querySelector('#video-player').ended",timeout=30000)
        await page.wait_for_function('videoCaptured === 6',timeout=15000)
        assert await page.locator('#video-frame-list .live-frame-thumb').count() == 6
        assert await page.evaluate('videoClassified < videoCaptured')
        await page.wait_for_function('videoClassified === 6',timeout=30000)
        assert sorted(positions) == [0,1,2,3,4,5], positions
        assert not errors, errors
        print('6 frames captured at seconds 0–5 and classified after a slow response')
        await page.locator('#stop-video').click()
        await browser.close()


if __name__ == '__main__':
    asyncio.run(main())
