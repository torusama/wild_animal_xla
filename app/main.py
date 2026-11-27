"""WildTrack local workspace. Image processing works without a trained model."""
import hashlib
import io
import json
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
import streamlit as st

from wildtrack.processing.filters import FilterConfig, apply_filters
from wildtrack.processing.video import process_video

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title='WildTrack AI', page_icon='🌿', layout='wide')
st.markdown(f"<style>{(ROOT / 'app/assets/style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark">W</div><div><div class="brand-name">WildTrack</div><div class="brand-sub">IMAGE & VIDEO LAB</div></div></div>', unsafe_allow_html=True)
    st.caption('KHÔNG GIAN LÀM VIỆC')
    page = st.radio('Điều hướng', ['Image Lab', 'Video Lab', 'Review dữ liệu', 'Analytics'], label_visibility='collapsed')
    st.divider()
    st.caption('MODEL')
    if (ROOT / 'models/best.pt').exists():
        st.success('Checkpoint đã sẵn sàng', icon='✓')
    else:
        st.caption('○ Chưa có checkpoint')
        st.caption('Xử lý ảnh và video vẫn dùng được.')


def page_header(section, title, description):
    st.markdown(f'<div class="eyebrow">{section}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="page-desc">{description}</div>', unsafe_allow_html=True)


@st.cache_resource
def load_predictor(path, modified):
    from wildtrack.classification.model import Predictor
    return Predictor(path)


def get_predictor(enabled):
    if not enabled:
        return None
    checkpoint = ROOT / 'models/best.pt'
    if not checkpoint.exists():
        st.info('Model chưa được train. M có thể tiếp tục dùng các bộ lọc.')
        return None
    try:
        return load_predictor(str(checkpoint), checkpoint.stat().st_mtime_ns)
    except (ImportError, RuntimeError, ValueError, OSError, KeyError) as exc:
        st.error(f'Không tải được model: {exc}')
        return None


def filter_controls(prefix):
    st.subheader('Điều chỉnh')
    if st.button('↺  Đặt lại', key=prefix+'_reset'):
        for key in list(st.session_state):
            if key.startswith(prefix+'_filter_'):
                del st.session_state[key]
        st.rerun()
    def slider(label, key, low, high, value, step=1):
        return st.slider(label, low, high, value, step, key=prefix+'_filter_'+key)
    def checkbox(label, key):
        return st.checkbox(label, key=prefix+'_filter_'+key)
    with st.expander('Màu sắc', expanded=True):
        brightness = slider('Độ sáng', 'brightness', -100, 100, 0)
        contrast = slider('Tương phản', 'contrast', 0.0, 3.0, 1.0, 0.05)
        saturation = slider('Bão hòa', 'saturation', 0.0, 3.0, 1.0, 0.05)
        logarithm = checkbox('Biến đổi logarithm', 'log')
        equalize = checkbox('Cân bằng độ chói', 'equalize')
    with st.expander('Hình học'):
        flip = checkbox('Lật ngang', 'flip')
        rotation = slider('Góc xoay', 'rotation', -180, 180, 0)
        tx = slider('Dịch ngang (px)', 'tx', -200, 200, 0)
        ty = slider('Dịch dọc (px)', 'ty', -200, 200, 0)
        scale = slider('Tỉ lệ affine', 'scale', 0.25, 2.0, 1.0, 0.05)
        resize = slider('Tỉ lệ resize', 'resize', 0.25, 2.0, 1.0, 0.05)
        interpolation = st.selectbox('Nội suy', ['bilinear', 'nearest'], key=prefix+'_filter_interp')
    with st.expander('Làm mịn'):
        gaussian = slider('Gaussian (1 = tắt)', 'gaussian', 1, 31, 1, 2)
        median = slider('Median (1 = tắt)', 'median', 1, 31, 1, 2)
    st.caption('Thứ tự: màu → hình học → làm mịn.')
    return FilterConfig(brightness=brightness, contrast=contrast, saturation=saturation,
                        logarithm=logarithm, equalize=equalize, flip=flip, rotation=rotation,
                        translate_x=tx, translate_y=ty, scale=scale, resize=resize,
                        interpolation=interpolation, gaussian=gaussian, median=median)


def png(image):
    data = io.BytesIO()
    Image.fromarray(image).save(data, format='PNG')
    return data.getvalue()


def empty_state(title, message):
    st.markdown(f'<div class="empty-state"><strong>{title}</strong>{message}</div>', unsafe_allow_html=True)


def prediction_panel(results, predictor):
    st.subheader('Kết quả phân loại')
    if len(results) == 2:
        a, b = results['original'], results['processed']
        st.caption(f"Top-1: {a['class_name']} → {b['class_name']} · Confidence thay đổi {b['confidence']-a['confidence']:+.2f} điểm %")
    columns = st.columns(len(results))
    for col, (branch, result) in zip(columns, results.items()):
        with col:
            label = 'Ảnh gốc' if branch == 'original' else 'Ảnh đã xử lý'
            st.metric(label, result['class_name'], f"{result['confidence']:.1f}% confidence")
            st.caption(f"Tiền xử lý + inference: {result['inference_ms']:.1f} ms")
            with st.expander('Xem xác suất tất cả lớp'):
                st.bar_chart(pd.DataFrame({'Xác suất': result['probabilities']}, index=predictor.classes))


def image_page():
    page_header('PHÒNG THÍ NGHIỆM / ẢNH', 'Image Lab', 'Tải ảnh lên, điều chỉnh và so sánh kết quả trên cùng một màn hình.')
    workspace, controls = st.columns([2.7, 1], gap='large')
    with controls:
        with st.container(border=True):
            config = filter_controls('image')
    with workspace:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">BƯỚC 01</div>', unsafe_allow_html=True)
            st.subheader('Chọn ảnh và chế độ')
            uploaded = st.file_uploader('Ảnh JPG hoặc PNG', type=['jpg', 'jpeg', 'png'])
            mode = st.radio('Chế độ làm việc', ['Chỉ xử lý ảnh', 'Chỉ phân loại ảnh gốc', 'Kết hợp'], horizontal=True)
        if not uploaded:
            empty_state('Chưa có ảnh để hiển thị', 'Chọn một ảnh ở phía trên để bắt đầu.')
            return
        predictor = get_predictor(mode != 'Chỉ xử lý ảnh')
        try:
            with Image.open(uploaded) as im:
                im.load()
                original = np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
            start = time.perf_counter()
            processed = apply_filters(original, config) if mode != 'Chỉ phân loại ảnh gốc' else original.copy()
            filter_ms = (time.perf_counter()-start)*1000
            with st.container(border=True):
                st.markdown('<div class="section-kicker">BƯỚC 02</div>', unsafe_allow_html=True)
                st.subheader('So sánh ảnh')
                columns = st.columns(2)
                results = {}
                for col, branch, image, label in [(columns[0], 'original', original, 'ẢNH GỐC'), (columns[1], 'processed', processed, 'ẢNH ĐÃ XỬ LÝ')]:
                    with col:
                        st.markdown(f'<div class="preview-label">{label}</div>', unsafe_allow_html=True)
                        st.image(image, width='stretch')
                        st.download_button('↓  Tải PNG', png(image), f'{branch}.png', key='download_'+branch)
                        if predictor and (branch == 'original' or mode == 'Kết hợp'):
                            result = predictor.predict(image)
                            results[branch] = result
                            overlay = Image.fromarray(image)
                            ImageDraw.Draw(overlay).text((8, 8), f"{result['class_name']} {result['confidence']:.1f}%", fill='white', stroke_width=2, stroke_fill='black')
                            st.download_button('↓  Ảnh có nhãn', png(np.asarray(overlay)), f'{branch}_prediction.png', key='overlay_'+branch)
                st.caption(f'Filter: {filter_ms:.1f} ms · Tổng xử lý: {filter_ms+sum(r["inference_ms"] for r in results.values()):.1f} ms')
                if results:
                    st.divider()
                    prediction_panel(results, predictor)
                st.download_button('↓  Xuất kết quả JSON', json.dumps({'filters':asdict(config),'filter_ms':filter_ms,'predictions':results}, ensure_ascii=False, indent=2), 'prediction.json')
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            st.error(f'Không đọc được ảnh: {exc}')


class VideoJob:
    def __init__(self, source, destination, config, predictor, stride, window):
        self.source = str(source)
        self.cancel = threading.Event()
        self.progress = None
        self.error = None
        self.done = False
        self.destination = destination
        def run():
            iterator = process_video(source, destination, config, predictor, stride, window)
            try:
                for progress in iterator:
                    self.progress = progress
                    if self.cancel.is_set() and not progress['complete']:
                        break
            except Exception as exc:
                self.error = str(exc)
            finally:
                iterator.close()
                self.done = True
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()


@st.fragment(run_every=0.5)
def video_status():
    job = st.session_state.get('video_job')
    if job is None:
        return
    progress = job.progress
    if progress:
        total = progress['total']
        if total > 0:
            st.progress(min(progress['frames']/total, 1.0), text=f"{progress['frames']} / {total} frame")
        else:
            st.caption(f"Đã xử lý {progress['frames']} frame")
    if not job.done:
        if st.button('Hủy xử lý'):
            job.cancel.set()
        return
    if job.error:
        st.error(job.error)
    elif progress and progress['complete']:
        st.success(f"Hoàn tất {progress['frames']} frame · {progress['duration']:.2f} giây · Audio đã bỏ")
        st.caption('Video dùng codec mp4v; nếu trình duyệt không phát được, tải về và mở bằng VLC.')
        with job.destination.open('rb') as f:
            st.download_button('↓  Tải video so sánh', f, 'comparison.mp4', 'video/mp4')
        if progress['timeline']:
            table = pd.DataFrame(progress['timeline']).drop(columns='probabilities')
            st.subheader('Timeline phân loại')
            st.dataframe(table, width='stretch')
            st.download_button('↓  Tải timeline CSV', table.to_csv(index=False), 'timeline.csv')
    elif job.cancel.is_set():
        st.info('Đã hủy xử lý.')


def video_page():
    page_header('PHÒNG THÍ NGHIỆM / VIDEO', 'Video Lab', 'Xem thử từng frame và xuất video so sánh hai nhánh cùng thời điểm.')
    workspace, controls = st.columns([2.7, 1], gap='large')
    with controls:
        with st.container(border=True):
            config = filter_controls('video')
    with workspace:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">BƯỚC 01</div>', unsafe_allow_html=True)
            st.subheader('Chọn video')
            uploaded = st.file_uploader('Video MP4', type=['mp4'])
            classify = st.checkbox('Phân loại trên cả hai nhánh')
            predictor = get_predictor(classify)
            if classify:
                a, b = st.columns(2)
                stride = a.number_input('Phân loại mỗi N frame', 1, 300, 15)
                window = b.number_input('Cửa sổ timeline (giây)', 1, 60, 5)
            else:
                stride, window = 15, 5
        if not uploaded:
            empty_state('Chưa có video để hiển thị', 'Chọn một file MP4 ở phía trên để bắt đầu.')
            video_status()
            return
        cache = ROOT/'data/video_jobs'
        cache.mkdir(exist_ok=True, parents=True)
        digest = hashlib.sha256(uploaded.getbuffer()).hexdigest()
        source = cache/(digest+'.mp4')
        if not source.exists():
            with source.open('wb') as f:
                f.write(uploaded.getbuffer())
        with st.container(border=True):
            st.markdown('<div class="section-kicker">BƯỚC 02</div>', unsafe_allow_html=True)
            st.subheader('Xem trước')
            st.video(str(source))
            timestamp = st.number_input('Xem frame tại giây', 0.0, value=0.0, step=0.5)
            cap = cv2.VideoCapture(str(source))
            try:
                cap.set(cv2.CAP_PROP_POS_MSEC, timestamp*1000)
                ok, frame = cap.read()
                if ok:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    filtered = apply_filters(rgb, config, fixed_canvas=True)
                    a, b = st.columns(2)
                    a.image(rgb, caption='Frame gốc', width='stretch')
                    b.image(filtered, caption='Frame đã xử lý', width='stretch')
                    st.download_button('↓  Tải snapshot', png(filtered), 'snapshot.png')
                else:
                    st.info('Không có frame tại thời điểm này.')
            finally:
                cap.release()
        with st.container(border=True):
            st.markdown('<div class="section-kicker">BƯỚC 03</div>', unsafe_allow_html=True)
            st.subheader('Xử lý và xuất')
            st.caption('Xuất hai nhánh cùng timestamp, giữ FPS cố định; audio được bỏ.')
            job = st.session_state.get('video_job')
            if st.button('Xử lý video', type='primary', disabled=(job is not None and not job.done) or (classify and predictor is None)):
                st.session_state.video_job = VideoJob(source, cache/(uuid.uuid4().hex+'.mp4'), config, predictor, int(stride), int(window))
                st.rerun()
            if job and job.source != str(source):
                st.caption('Kết quả bên dưới thuộc video đã xử lý trước đó.')
            video_status()


def review_page():
    page_header('DỮ LIỆU / REVIEW', 'Review dữ liệu', 'Kiểm tra nhãn từng ảnh trước khi đưa vào dataset huấn luyện.')
    path = ROOT/'data/manifests/review.csv'
    if not path.exists():
        empty_state('Chưa có ảnh để review', 'Khi ảnh được tải xong, danh sách sẽ xuất hiện tại đây.')
        return
    data = pd.read_csv(path, dtype={'id':str,'sha256':str}, keep_default_na=False)
    if data.empty:
        empty_state('Danh sách review đang trống', 'Chưa có ảnh tải thành công.')
        return
    done = int(data.decision.isin(['accept','reject']).sum())
    a, b, c = st.columns(3)
    a.metric('Tổng ảnh', f'{len(data):,}')
    b.metric('Đã xem', f'{done:,}')
    c.metric('Chưa xem', f'{len(data)-done:,}')
    st.caption('Nhận ảnh khi đúng loài, chỉ một loài và đủ rõ để nhận dạng. Nhãn theo chuỗi có thể sai từng frame.')
    with st.container(border=True):
        a, b, c = st.columns([2, 1, 1.3])
        species = a.selectbox('Lớp', sorted(data.class_slug.unique()))
        split = b.selectbox('Tập dữ liệu', ['val', 'test', 'train'])
        pending = c.checkbox('Chỉ ảnh chưa review', True)
        selected = data[(data.class_slug == species) & (data.split == split)]
        if pending:
            selected = selected[selected.decision == '']
        st.caption(f'{len(selected):,} ảnh phù hợp · 8 ảnh mỗi trang')
        if selected.empty:
            empty_state('Không có ảnh phù hợp', 'Thử lớp hoặc tập dữ liệu khác.')
            return
        page_index = st.number_input('Trang', 1, max(1, (len(selected)-1)//8+1), 1)
        batch = selected.iloc[(int(page_index)-1)*8:int(page_index)*8]
        with st.form('review'):
            decisions = {}
            columns = st.columns(2)
            for i, row in enumerate(batch.itertuples()):
                with columns[i%2]:
                    image_path = (ROOT/'data/staging'/row.local_name).resolve()
                    if image_path.parent != (ROOT/'data/staging').resolve():
                        raise ValueError('Invalid staging path')
                    if image_path.exists():
                        st.image(str(image_path), caption=row.id, width='stretch')
                    else:
                        st.warning('Thiếu file ảnh')
                    choices = ['', 'accept', 'reject']
                    decision = st.selectbox('Quyết định', choices, index=choices.index(row.decision), key='decision_'+row.id, format_func=lambda x:{'':'Chưa quyết định','accept':'Nhận','reject':'Loại'}[x])
                    note = st.text_input('Ghi chú', value=row.review_note, key='note_'+row.id)
                    decisions[row.id] = (row.sha256, decision, note)
            if st.form_submit_button('Lưu quyết định', type='primary'):
                latest = pd.read_csv(path, dtype={'id':str,'sha256':str}, keep_default_na=False)
                for ident, (sha, decision, note) in decisions.items():
                    mask = (latest.id == ident) & (latest.sha256 == sha)
                    latest.loc[mask, ['decision','review_note']] = [decision,note]
                temp = path.with_suffix('.tmp')
                latest.to_csv(temp, index=False)
                temp.replace(path)
                st.success('Đã lưu các quyết định đang hiển thị.')


def analytics_page():
    page_header('DỮ LIỆU / KẾT QUẢ', 'Analytics', 'Theo dõi dữ liệu, tiến trình và kết quả đánh giá đã được lưu.')
    summary_path = ROOT/'results/dataset/metadata_summary.json'
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        a, b, c = st.columns(3)
        a.metric('Ảnh trong metadata', f"{summary['images']:,}")
        b.metric('Ảnh ứng viên hợp lệ', f"{summary['eligible']:,}")
        c.metric('Ảnh đa nhãn', f"{summary['multi_label']:,}")
    tabs = st.tabs(['Dữ liệu', 'Huấn luyện', 'Đánh giá', 'Filter study'])
    with tabs[0]:
        with st.container(border=True):
            st.subheader('Kế hoạch dataset')
            plan = ROOT/'data/manifests/download_plan.csv'
            if plan.exists():
                frame = pd.read_csv(plan)
                a, b = st.columns(2)
                a.metric('Ảnh trong plan', f'{len(frame):,}')
                b.metric('Camera', f'{frame.camera.nunique():,}')
                st.caption(f'Số camera xuất hiện ở nhiều split: {int((frame.groupby("camera").split.nunique()>1).sum())}')
                st.dataframe(pd.crosstab(frame.class_slug, frame.split), width='stretch')
            else:
                empty_state('Chưa có plan', 'Bảng phân bố sẽ xuất hiện sau khi tạo plan.')
            final = ROOT/'results/dataset/final_summary.json'
            if final.exists():
                with st.expander('Thông tin dataset đã finalize'):
                    st.json(json.loads(final.read_text(encoding='utf-8')))
            else:
                st.info('Dataset chưa được finalize.')
    with tabs[1]:
        st.subheader('Lịch sử huấn luyện')
        history = ROOT/'results/classifier/history.csv'
        if history.exists():
            st.line_chart(pd.read_csv(history).set_index('epoch'))
        else:
            empty_state('Chưa có lần train', 'Biểu đồ sẽ xuất hiện sau khi huấn luyện.')
    with tabs[2]:
        st.subheader('Đánh giá trên tập test')
        metrics = ROOT/'results/classifier/test_metrics.json'
        matrix = ROOT/'results/classifier/confusion_matrix.csv'
        if metrics.exists():
            result = json.loads(metrics.read_text(encoding='utf-8'))
            a, b, c = st.columns(3)
            a.metric('Accuracy', f"{result['accuracy']:.2%}")
            b.metric('Macro F1', f"{result['macro_f1']:.3f}")
            c.metric('Weighted F1', f"{result['weighted_f1']:.3f}")
            with st.expander('Chi tiết từng lớp'):
                st.json(result.get('report', {}))
            if matrix.exists():
                st.subheader('Confusion matrix')
                st.dataframe(pd.read_csv(matrix, index_col=0).style.background_gradient(cmap='Greens'), width='stretch')
        else:
            empty_state('Chưa có kết quả đánh giá', 'Metrics sẽ xuất hiện sau khi đánh giá checkpoint thật.')
    with tabs[3]:
        st.subheader('Ảnh hưởng của filter')
        found = False
        for split in ['val', 'test']:
            study = ROOT/'results/filter_study'/split/'summary.csv'
            if study.exists():
                found = True
                st.caption(split.upper())
                st.dataframe(pd.read_csv(study), width='stretch')
        if not found:
            empty_state('Chưa có thí nghiệm filter', 'Kết quả so sánh sẽ xuất hiện tại đây.')


{'Image Lab':image_page, 'Video Lab':video_page, 'Review dữ liệu':review_page, 'Analytics':analytics_page}[page]()
