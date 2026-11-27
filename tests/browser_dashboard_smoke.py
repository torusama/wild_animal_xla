"""Run against a local server: real browser, real current model and chart downloads."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/dashboard_browser_20261126'


def main():
    OUT.mkdir(exist_ok=True);errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='chrome',headless=True)
        page=browser.new_page(viewport=dict(width=1512,height=1100),device_scale_factor=1)
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto('http://127.0.0.1:8502',wait_until='networkidle')
        assert page.locator('#image-model option').count()==1
        assert page.locator('#image-model').input_value()=='wildtrack'
        page.locator('[data-page="analytics"]').click()
        page.wait_for_function("document.getElementById('model-class-quality').data?.length===3")
        page.wait_for_function("document.querySelector('#model-class-quality svg.main-svg')?.getBoundingClientRect().width>500")
        assert page.locator('#model-class-quality .point').count()>20
        page.screenshot(path=str(OUT/'model-quality.png'),full_page=True)
        page.locator('[data-model-tab="confusion"]').click()
        page.locator('#confusion-mode').select_option('normalized')
        page.wait_for_function("document.getElementById('model-confusion').data?.[0].z[0].reduce((a,b)=>a+b,0)>99")
        page.screenshot(path=str(OUT/'model-confusion.png'),full_page=True)
        page.locator('[data-model-tab="training"]').click()
        assert page.locator('#model-training').evaluate('(e)=>e.data.length')==2
        page.locator('[data-page="image"]').click()
        page.locator('#image-input').set_input_files('D:/SL-dong-vat-set-2130-1696935074.jpg')
        page.wait_for_function("document.getElementById('image-original').src.startsWith('data:')")
        with page.expect_response(lambda r:'/api/image' in r.url and r.request.method=='POST',timeout=90000) as response:
            page.locator('#classify-image').click()
        payload=response.value.json();assert payload['predictions']['original']['class_name']=='lion'
        page.wait_for_function("document.getElementById('image-labels').data?.[0].x?.length>0")
        assert page.locator('#image-insight-kpis').inner_text().strip()
        page.locator('[data-insight="image"]').scroll_into_view_if_needed()
        page.screenshot(path=str(OUT/'image-insights.png'),full_page=True)
        for format in ('svg','png'):
            with page.expect_download(timeout=30000) as download:
                page.locator(f'#page-image [data-chart="image-labels"][data-format="{format}"]').click()
            download.value.save_as(OUT/f'image-labels.{format}')
        with page.expect_download() as download:
            page.locator('#page-image [data-export="csv"]').click()
        download.value.save_as(OUT/'image-data.csv')
        # A second page confirms data survives a frontend reload.
        page.reload(wait_until='networkidle')
        page.wait_for_function("document.getElementById('image-labels').data?.[0].x?.length>0")
        page.set_viewport_size(dict(width=390,height=844))
        page.locator('[data-insight="image"]').scroll_into_view_if_needed()
        page.screenshot(path=str(OUT/'mobile-insights.png'),full_page=True)
        width=page.evaluate('({scroll:document.documentElement.scrollWidth,view:innerWidth})')
        assert width['scroll']<=width['view']+2,width
        browser.close()
    report=dict(page_errors=errors,checks=dict(single_current_model=True,model_charts=True,normalized_confusion=True,training_chart=True,actual_classification=True,download_png=(OUT/'image-labels.png').stat().st_size>1000,download_svg=(OUT/'image-labels.svg').stat().st_size>1000,download_csv=(OUT/'image-data.csv').stat().st_size>100,persistent_after_reload=True,mobile_no_horizontal_overflow=True))
    (OUT/'smoke.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    if errors:raise RuntimeError(errors)


if __name__=='__main__':main()
