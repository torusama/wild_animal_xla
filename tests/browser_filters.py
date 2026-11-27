"""Kiểm tra điều khiển filter trên trình duyệt với API xử lý ảnh thật."""
import base64
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from wildtrack.processing.filters import FilterConfig, apply_filters

ROOT = Path(__file__).resolve().parents[1]


# Đọc ảnh từ data URL để đối chiếu kết quả từng pixel.
def decode_image(url):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(',', 1)[1]))).convert('RGB'))


# Chạy từng filter và kiểm tra ảnh tải về khớp kết quả đang hiển thị.
def main():
    image = np.random.default_rng(42).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    conditions = [dict(brightness=-40), dict(contrast=1.5), dict(saturation=0.5),
                  dict(logarithm=True), dict(equalize=True), dict(flip=True),
                  dict(rotation=15), dict(translate_x=10), dict(translate_y=-10),
                  dict(scale=1.5), dict(resize=0.5), dict(interpolation='nearest', resize=1.5),
                  dict(gaussian=5), dict(median=5), dict(contrast=1.5, brightness=-20, logarithm=True, median=3)]
    with tempfile.TemporaryDirectory() as temporary, sync_playwright() as playwright:
        path = Path(temporary) / 'filters.png'
        Image.fromarray(image).save(path)
        browser = playwright.chromium.launch(channel='chrome', headless=True)
        page = browser.new_page(viewport={'width': 1440, 'height': 1000})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto('http://127.0.0.1:8502', wait_until='networkidle')
        with page.expect_response(lambda response: response.url.endswith('/api/image') and response.request.method == 'POST'):
            page.locator('#image-input').set_input_files(str(path))
        for condition in conditions:
            with page.expect_response(lambda response: response.url.endswith('/api/image') and response.request.method == 'POST') as pending:
                page.evaluate('''condition => {
                    clearTimeout(imageTimer);
                    configs.image = {...defaults};
                    renderControls('image');
                    for (const [key, value] of Object.entries(condition)) {
                        const control = document.querySelector(`#image-controls [data-key="${key}"]`);
                        if (control.type === 'checkbox') control.checked = value;
                        else control.value = String(value);
                        control.dispatchEvent(new Event('input', {bubbles:true}));
                    }
                }''', condition)
            response = pending.value
            assert response.status == 200, (condition, response.text())
            payload = response.json()
            expected = apply_filters(image, FilterConfig(**condition))
            np.testing.assert_array_equal(decode_image(payload['processed']), expected, err_msg=str(condition))
            np.testing.assert_array_equal(decode_image(payload['original']), image)
            page.wait_for_function('(url) => document.querySelector("#download-image").href === url', arg=payload['processed'])
        # Kiểm tra ảnh snapshot video theo đúng preview filter hiện tại.
        page.locator('[data-page=video]').click()
        image_url = 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()
        with page.expect_response(lambda response: response.url.endswith('/api/image') and response.request.method == 'POST') as pending:
            page.evaluate('''url => {
                configs.video = {...defaults, brightness:20};
                videoSelected = {original_raw:url, original_image:url, video_time:0,
                                 original:{class_name:'fixture', confidence:100, inference_ms:0},
                                 filterSignature:'old', processed_image:url};
                showVideoFrame(videoSelected);
            }''', image_url)
        processed = pending.value.json()['processed']
        page.wait_for_function('(url) => document.querySelector("#video-snapshot").href === url', arg=processed)
        page.wait_for_function('(url) => document.querySelector("#video-frame-processed").src === url', arg=processed)
        assert processed != image_url
        # Kiểm tra chỉnh frame livestream dùng cùng pipeline mà không kết nối nguồn ngoài.
        page.locator('[data-page=live]').click()
        with page.expect_response(lambda response: response.url.endswith('/api/image') and response.request.method == 'POST') as pending:
            page.evaluate('''url => {
                configs.live = {...defaults, equalize:true, gaussian:3};
                liveSelected = {original_image:url, processed_image:url, video_time:0,
                                processing_ms:0, classes:['fixture'],
                                original:{class_name:'fixture',confidence:100,probabilities:[1],inference_ms:0}};
                processSelectedFrame(false);
            }''', image_url)
        processed = pending.value.json()['processed']
        expected = apply_filters(image, FilterConfig(equalize=True, gaussian=3), fixed_canvas=True)
        np.testing.assert_array_equal(decode_image(processed), expected)
        page.wait_for_function('(url) => document.querySelector("#live-processed").src === url', arg=processed)
        page.wait_for_function('(url) => document.querySelector("#live-snapshot").href === url', arg=processed)
        assert not errors, errors
        page.set_viewport_size({'width': 390, 'height': 844})
        width = page.evaluate('({content:document.documentElement.scrollWidth,viewport:innerWidth})')
        assert width['content'] <= width['viewport'] + 2, width
        browser.close()
    report = {'filter_conditions': len(conditions), 'actual_image_api': True,
              'pixel_exact_against_processing_pipeline': True, 'original_preserved': True,
              'downloaded_image_matches_preview': True, 'video_snapshot_matches_processed_frame': True,
              'live_edited_frame_uses_real_filter_api': True, 'live_snapshot_matches_processed_frame': True,
              'mobile_overflow': False, 'page_errors': errors}
    out = ROOT / 'results/submission_review'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'browser_filters.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
