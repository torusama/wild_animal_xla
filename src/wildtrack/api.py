"""Local REST API serving the image/video workspace and reviewed dataset."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import base64
import io
import hashlib
import importlib.util
import json
import os
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Query
from fastapi.responses import FileResponse, StreamingResponse, Response
from starlette.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from wildtrack.processing.filters import FilterConfig, apply_filters, has_geometric_changes
from wildtrack.processing.video import process_video
from wildtrack.processing.live import LiveSession, validate_stream_url
from wildtrack.classification.detection import annotate_detections
from wildtrack.classification.selection import scene_assets, verify_scene_assets
from wildtrack.model_assets import ensure_models
from wildtrack.sample_assets import ensure_samples
from wildtrack.analytics import AnalysisStore, MODEL_ID, MODEL_NAME, model_report, observations_csv

ROOT = Path(__file__).resolve().parents[2]


# Chuẩn bị tài nguyên khi mở server và dừng phiên khi thoát.
@asynccontextmanager
async def lifespan(app):
    if (ROOT/'configs/model_download.json').is_file():
        await run_in_threadpool(ensure_models, ROOT)
    if (ROOT/'configs/sample_download.json').is_file():
        await run_in_threadpool(ensure_samples, ROOT)
    if os.environ.get('WILDTRACK_PRELOAD_MODEL') == '1':
        print('[WildTrack] Loading ConvNeXt classifier and MegaDetector (YOLO)...', flush=True)
        await run_in_threadpool(get_predictor)
        print('[WildTrack] ConvNeXt and MegaDetector loaded successfully.', flush=True)
    analysis_store().recover_interrupted()
    yield
    for session in list(live_sessions.values()):session.stop()
    for job in list(jobs.values()):job['cancel'].set()


app = FastAPI(title='WildTrack API',lifespan=lifespan)
jobs = {}
jobs_lock = threading.Lock()
predictor_lock = threading.Lock()
predictors = {}
warmup_executor = ThreadPoolExecutor(max_workers=2)
warmup_futures = {}
warmup_lock = threading.Lock()
live_sessions = {}
live_sessions_lock = threading.Lock()
video_sessions = {}
video_sessions_lock = threading.Lock()
server_instance = uuid.uuid4().hex


# Đọc và kiểm tra cấu hình filter từ request.
def settings(raw):
    try:
        return FilterConfig(**json.loads(raw))
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, f'Cấu hình filter không hợp lệ: {exc}') from exc


# Mã hóa ảnh RGB thành PNG để trả về trình duyệt.
def encode_png(image):
    out = io.BytesIO()
    Image.fromarray(image).save(out, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(out.getvalue()).decode('ascii')


# Lấy đường dẫn checkpoint của model được chọn.
def checkpoint_path(model):
    if model == MODEL_ID:return selected_scene_assets()['checkpoint']
    raise HTTPException(400, 'Model không hợp lệ')


# Đọc cấu hình classifier và detector đã được chấp nhận.
def selected_scene_assets():
    try:
        return scene_assets(ROOT)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        raise HTTPException(503,f'Không tải được lựa chọn model đã kiểm tra: {exc}') from exc


# Kiểm tra weights và thư viện cần để phân loại.
def validate_model_ready(model=MODEL_ID):
    checkpoint = checkpoint_path(model)
    if not checkpoint.exists():
        raise HTTPException(409, 'Chưa có model đã train. Hãy chọn chế độ chỉ xử lý.')
    if model == MODEL_ID:
        detector_path = selected_scene_assets()['detector']
        if not detector_path.is_file():
            raise HTTPException(503, 'Không tải được model: Chưa có weights MegaDetector; chạy setup detector.')
        if importlib.util.find_spec('ultralytics') is None:
            raise HTTPException(503, 'Không tải được model: Thiếu thư viện ultralytics.')
    return checkpoint


# Tìm bộ dự đoán đã nạp và còn khớp weights hiện tại.
def _cached_predictor(model):
    checkpoint = checkpoint_path(model)
    detector_path = selected_scene_assets()['detector'] if model==MODEL_ID else None
    modified = (checkpoint.stat().st_mtime_ns,
                detector_path.stat().st_mtime_ns if model == MODEL_ID and detector_path.exists() else None)
    cached = predictors.get(model)
    if cached is not None and cached[0] == modified and cached[1] == str(checkpoint):
        return cached[2]
    return None


# Nạp hoặc dùng lại bộ dự đoán của model hiện tại.
def get_predictor(model=MODEL_ID):
    checkpoint = validate_model_ready(model)
    with predictor_lock:
        assets = selected_scene_assets() if model==MODEL_ID else None
        detector_path = assets['detector'] if assets else None
        modified = (checkpoint.stat().st_mtime_ns,
                    detector_path.stat().st_mtime_ns if model == MODEL_ID and detector_path.exists() else None)
        cached = predictors.get(model)
        if cached is None or cached[0] != modified or cached[1] != str(checkpoint):
            try:
                if assets: verify_scene_assets(assets)
                from wildtrack.classification.model import Predictor
                selected = Predictor(checkpoint)
                if model == MODEL_ID:
                    if not detector_path.is_file():
                        raise OSError('Chưa có weights MegaDetector; chạy setup detector.')
                    from wildtrack.classification.detection import AnimalDetector, ScenePredictor
                    selected = ScenePredictor(selected, AnimalDetector(detector_path, str(selected.device)))
                predictors[model] = (modified, str(checkpoint), selected)
            except (ImportError, RuntimeError, ValueError, OSError, KeyError) as exc:
                raise HTTPException(503, f'Không tải được model: {exc}') from exc
        return predictors[model][2]


_REAL_GET_PREDICTOR = get_predictor


class _AsyncPredictor:
    """Wait on a background-loaded predictor only when inference begins."""
    # Giữ tác vụ nạp model để chờ khi cần suy luận.
    def __init__(self, future):
        self._future = future

    # Kiểm tra model đã được nạp xong hay chưa.
    def ready(self):
        return self._future.done()

    # Chờ bộ dự đoán được nạp và trả kết quả.
    def wait_ready(self):
        return self._future.result()

    # Lấy danh sách lớp từ bộ dự đoán đã nạp.
    @property
    def classes(self):
        return self._future.result().classes

    # Dự đoán nhãn và xác suất cho một ảnh.
    def predict(self, image):
        return self._future.result().predict(image)

    # Phân loại các vùng động vật đã được xác định.
    def predict_with_proposals(self, image, proposals):
        predictor = self._future.result()
        predict = getattr(predictor, 'predict_with_proposals', None)
        if callable(predict):
            return predict(image, proposals)
        return predictor.predict(image)


# Nạp model ở luồng nền để giao diện không phải chờ.
def _start_predictor_future(model):
    checkpoint = validate_model_ready(model)
    key = (model, str(checkpoint))
    with warmup_lock:
        existing = warmup_futures.get(key)
        if existing is not None and not existing.done():
            return existing
        if existing is not None and existing.done():
            try:
                existing.result()
                if _cached_predictor(model) is not None:
                    return existing
            except Exception:
                pass
        future = warmup_executor.submit(get_predictor, model)
        warmup_futures[key] = future
        return future


# Trả trạng thái hiện tại của tài nguyên hoặc phiên xử lý.
@app.get('/api/status')
def status():
    assets=selected_scene_assets()
    return {'model_ready': assets['checkpoint'].exists() and assets['detector'].exists() and importlib.util.find_spec('ultralytics') is not None,
            'model_id':MODEL_ID,'model_name':MODEL_NAME,'model_version':assets['version'],
            'runtime_available': all(importlib.util.find_spec(x) is not None for x in ('torch','torchvision')),
            'review_sample_ready': (ROOT/'data/kaggle_presence_pilot_20261124/fixed_review_sample.csv').is_file()}


# Theo dõi phiên bản giao diện để tải lại khi phát triển.
@app.get('/api/dev-version')
def dev_version():
    if os.environ.get('WILDTRACK_DEV_RELOAD') != '1':
        return {'enabled':False}
    assets = [ROOT/'web'/name for name in ('index.html','style.css','app.js','live.js','video.js','video-export.js','video-layout.js','samples.js','samples.css','analytics.js','analytics.css','charts.js')]
    versions = [str(path.stat().st_mtime_ns) if path.exists() else 'missing' for path in assets]
    return {'enabled':True, 'version':':'.join([server_instance,*versions])}


class LiveStart(BaseModel):
    url: str
    model: str = MODEL_ID
    config: str = '{}'


class LiveConfig(BaseModel):
    config: str


class LiveWarmup(BaseModel):
    model: str = MODEL_ID


# Kiểm tra filter trước khi áp dụng lên livestream.
def live_settings(raw):
    config = settings(raw)
    try:
        apply_filters(np.zeros((2,2,3), dtype=np.uint8), config, fixed_canvas=True)
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, f'Cấu hình filter không hợp lệ: {exc}') from exc
    return config


# Nạp trước model dùng cho phân loại livestream.
@app.post('/api/live/warmup')
def warmup_live(request: LiveWarmup):
    validate_model_ready(request.model)
    cached = _cached_predictor(request.model)
    if cached is not None:
        return {'ready': True}
    _start_predictor_future(request.model)
    return {'ready': False}


# Tạo phiên đọc stream và lưu các kết quả phân loại.
@app.post('/api/live')
def start_live(request: LiveStart):
    try:
        url = validate_stream_url(request.url.strip())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    config = live_settings(request.config)
    with live_sessions_lock:
        if any(s.status()['state'] in ('connecting','reconnecting','live','recorded') for s in live_sessions.values()):
            raise HTTPException(409, 'Đang có stream chạy. Hãy dừng stream trước.')
        live_sessions.clear()
        if get_predictor is not _REAL_GET_PREDICTOR:
            predictor = get_predictor(request.model)
        else:
            validate_model_ready(request.model)
            predictor = _cached_predictor(request.model)
            if predictor is None:
                predictor = _AsyncPredictor(_start_predictor_future(request.model))
        session = LiveSession(url, config, predictor, predictor_lock)
        ident = uuid.uuid4().hex
        store=analysis_store()
        run_id=store.start('live','Livestream',selected_scene_assets()['version'],asdict(config))
        # Ghi dự đoán hai nhánh của frame livestream.
        def save_live(result):
            for branch in ('original','processed'):
                store.record(run_id,result['frame_seq'],branch,dict(result[branch],class_names=result['classes'],filter_config=result['filter_config'],config_version=result['config_version']),result.get('video_time'))
        session.analysis_sink=save_live
        session.analysis_finish=lambda state:store.finish(run_id,state)
        session.analysis_run_id=run_id
        live_sessions[ident] = session
        session.start()
    return {'id':ident,'analysis_run_id':run_id}


# Tìm phiên livestream theo mã định danh.
def find_live(ident):
    with live_sessions_lock:
        session = live_sessions.get(ident)
    if session is None: raise HTTPException(404, 'Không tìm thấy stream')
    return session


# Trả trạng thái và đồng bộ thời điểm livestream.
@app.get('/api/live/{ident}')
def live_status(ident: str, position: float | None = None):
    session = find_live(ident)
    if position is not None:
        try:
            session.update_video_time(position)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    return session.status()


# Truyền các frame xem trước đến trình duyệt.
@app.get('/api/live/{ident}/preview')
def live_preview(ident: str):
    session = find_live(ident)
    if session.status()['state'] in ('error','stopped'):
        raise HTTPException(409, 'Stream đã dừng')
    return StreamingResponse(session.preview_frames(), media_type='multipart/x-mixed-replace; boundary=frame',
                             headers={'Cache-Control':'no-store'})


# Cập nhật filter cho phiên livestream đang chạy.
@app.post('/api/live/{ident}/config')
def update_live_config(ident: str, request: LiveConfig):
    session = find_live(ident)
    config = live_settings(request.config)
    if session.status()['state'] in ('error','stopped'):
        raise HTTPException(409, 'Stream đã dừng')
    session.update_config(config)
    return {'updated':True}


# Dừng phiên livestream được yêu cầu.
@app.post('/api/live/{ident}/stop')
def stop_live(ident: str):
    find_live(ident).stop()
    return {'state':'stopped'}


# Xử lý ảnh và so sánh dự đoán trước sau filter.
@app.post('/api/image')
async def image(file: UploadFile = File(...), config: str = Form('{}'), mode: str = Form('process'), model: str = Form(MODEL_ID), fixed_canvas: bool = Form(False), context: str = Form('image')):
    if context not in ('image','video','live'):raise HTTPException(400,'Ngữ cảnh phân tích không hợp lệ')
    if mode not in ('process', 'classify', 'combined'):
        raise HTTPException(400, 'Chế độ không hợp lệ')
    content = await file.read(25*1024*1024+1)
    if len(content)>25*1024*1024:
        raise HTTPException(413, 'Ảnh vượt giới hạn 25 MB')
    try:
        with Image.open(io.BytesIO(content)) as im:
            im.load()
            original = np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
        start = time.perf_counter()
        filter_config = settings(config)
        result = apply_filters(original, filter_config, fixed_canvas=fixed_canvas) if mode != 'classify' else original.copy()
        elapsed = (time.perf_counter()-start)*1000
    except (OSError, ValueError, Image.DecompressionBombError, UnidentifiedImageError) as exc:
        raise HTTPException(400, f'Không đọc được ảnh: {exc}') from exc
    predictions = {}
    if mode != 'process':
        selected_model = get_predictor(model)
        with predictor_lock:
            predictions['original'] = selected_model.predict(original)
            if mode == 'combined':
                predict_with_proposals = getattr(selected_model, 'predict_with_proposals', None)
                if callable(predict_with_proposals) and not has_geometric_changes(filter_config):
                    predictions['processed'] = predict_with_proposals(
                        result, predictions['original'].get('detections', []))
                else:
                    predictions['processed'] = selected_model.predict(result)
    annotated = {key+'_annotated':encode_png(annotate_detections(original if key == 'original' else result, p))
                 for key,p in predictions.items() if 'detections' in p}
    run_id=None
    if predictions:
        store=analysis_store();run_id=store.start(context,Path(file.filename or 'Ảnh').name,selected_scene_assets()['version'],asdict(filter_config),dict(width=original.shape[1],height=original.shape[0],mode=mode,filter_ms=elapsed))
        for branch,prediction in predictions.items():store.record(run_id,0,branch,dict(prediction,class_names=selected_model.classes))
        store.finish(run_id)
    return {**annotated, 'analysis_run_id':run_id,'original':encode_png(original), 'processed':encode_png(result), 'filter_ms':elapsed,
            'width':int(original.shape[1]), 'height':int(original.shape[0]), 'predictions':predictions,
            'classes':selected_model.classes if predictions else [], 'model':model if predictions else None}


class ReviewDecision(BaseModel):
    id: str
    sha256: str
    decision: str
    note: str = ''


# Đọc bảng quyết định review dữ liệu.
def read_review():
    path = ROOT/'data/manifests/review.csv'
    if not path.exists(): return pd.DataFrame()
    return pd.read_csv(path, dtype={'id':str,'sha256':str}, keep_default_na=False)


# Lọc và phân trang ảnh cần review.
@app.get('/api/review')
def review(species: str = '', split: str = 'test', pending: bool = True, page: int = 1, scope: str = 'all'):
    if scope not in ('all','sample'): raise HTTPException(400, 'Phạm vi review không hợp lệ')
    data = read_review()
    if data.empty: return {'classes':[], 'total':0, 'done':0, 'items':[], 'pages':0}
    sample_path=ROOT/'data/kaggle_presence_pilot_20261124/fixed_review_sample.csv'
    if scope=='sample':
        if not sample_path.exists(): raise HTTPException(404,'Chưa có mẫu đánh giá cố định')
        sample=pd.read_csv(sample_path,dtype={'id':str,'sha256':str},usecols=['id','sha256'],keep_default_na=False)
        if sample.id.duplicated().any(): raise HTTPException(409,'Mẫu đánh giá có ID trùng')
        data=sample.merge(data,on=['id','sha256'],how='inner',validate='one_to_one')
        if len(data)!=len(sample): raise HTTPException(409,'Mẫu đánh giá không khớp review hiện tại')
    classes = sorted(data.class_slug.unique().tolist())
    if not species: species = classes[0]
    subset = data[(data.class_slug==species)&(data.split==split)]
    if pending: subset = subset[subset.decision=='']
    page=max(1,page)
    columns=['id','sha256','class_slug','split','decision','review_note']
    items=subset.iloc[(page-1)*8:page*8][columns].to_dict(orient='records')
    return {'classes':classes,'species':species,'total':len(data),'done':int(data.decision.isin(['accept','reject']).sum()),
            'count':len(subset),'pages':(len(subset)+7)//8,'items':items}


# Lấy ảnh review và chỉ khôi phục nguồn khớp hash.
@app.get('/api/review/image/{sha256}')
def review_image(sha256: str):
    if len(sha256)!=64 or any(c not in '0123456789abcdef' for c in sha256): raise HTTPException(400,'Invalid image ID')
    data=read_review()
    if data.empty: raise HTTPException(404,'Ảnh không tồn tại')
    rows=data[data.sha256==sha256]
    if rows.empty: raise HTTPException(404,'Ảnh không tồn tại')
    stage=(ROOT/'data/staging').resolve()
    path=(stage/rows.iloc[0].local_name).resolve()
    if path.parent!=stage: raise HTTPException(404,'Không tìm thấy file ảnh')
    if not path.is_file():
        # Restore the original reviewed thumbnail only when the source still matches.
        import requests
        row=rows.iloc[0]
        name=str(row.file_name)
        if not name or any(part in ('', '.', '..') for part in name.split('/')) or '\\' in name:
            raise HTTPException(404,'Đường dẫn ảnh không hợp lệ')
        url='https://storage.googleapis.com/public-datasets-lila/snapshot-safari-2024-expansion/'+quote(name,safe='/')
        try:
            with requests.get(url,stream=True,timeout=(10,30),allow_redirects=False) as response:
                response.raise_for_status();data=bytearray()
                for chunk in response.iter_content(65536):
                    data.extend(chunk)
                    if len(data)>20*1024*1024:raise ValueError('Ảnh vượt giới hạn')
            if hashlib.sha256(data).hexdigest()!=row.raw_sha256:raise ValueError('Ảnh nguồn đã thay đổi')
            with Image.open(io.BytesIO(data)) as im:
                im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((512,512),Image.Resampling.LANCZOS)
                out=io.BytesIO();im.save(out,format='JPEG',quality=90)
            if hashlib.sha256(out.getvalue()).hexdigest()!=sha256:raise ValueError('Ảnh không khớp bản đã review')
            stage.mkdir(parents=True,exist_ok=True)
            tmp=stage/(uuid.uuid4().hex+'.tmp');tmp.write_bytes(out.getvalue());tmp.replace(path)
        except (requests.RequestException,OSError,ValueError,Image.DecompressionBombError,UnidentifiedImageError) as exc:
            if 'tmp' in locals():tmp.unlink(missing_ok=True)
            raise HTTPException(503,f'Không khôi phục được ảnh review: {exc}') from exc
    return FileResponse(path,media_type='image/jpeg')


# Lưu quyết định review theo đúng định danh ảnh.
@app.post('/api/review')
def save_review(decisions: list[ReviewDecision]):
    path=ROOT/'data/manifests/review.csv'
    data=read_review()
    if data.empty: raise HTTPException(404,'Không có review')
    for item in decisions:
        if item.decision not in ('','accept','reject'): raise HTTPException(400,'Quyết định không hợp lệ')
        mask=(data.id==item.id)&(data.sha256==item.sha256)
        if mask.sum()!=1: raise HTTPException(409,'Ảnh đã thay đổi, vui lòng tải lại trang')
        data.loc[mask,['decision','review_note']]=[item.decision,item.note]
    temp=path.with_name('review.'+uuid.uuid4().hex+'.tmp')
    try:
        data.to_csv(temp,index=False)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return {'saved':len(decisions)}


# Mở kho lịch sử phân tích SQLite của project.
def analysis_store():return AnalysisStore(ROOT/'data/analytics/wildtrack.sqlite3')


# Tổng hợp lịch sử dự đoán theo bộ lọc được chọn.
@app.get('/api/analytics')
def analytics(kind: str='all',branch: str='original',days: int=Query(0,ge=0,le=3650),run_id: str | None=None):
    try:return analysis_store().summary(kind,branch,days,run_id)
    except ValueError as exc:raise HTTPException(400,str(exc)) from exc


# Trả số liệu đánh giá model cho giao diện.
@app.get('/api/analytics/model')
def analytics_model():return model_report(ROOT)


# Xuất lịch sử phân tích thành JSON hoặc CSV.
@app.get('/api/analytics/export')
def export_analytics(kind: str='all',branch: str='original',days: int=Query(0,ge=0,le=3650),run_id: str | None=None,format: str='json'):
    if format not in ('json','csv'):raise HTTPException(400,'Định dạng không hợp lệ')
    try:data=analysis_store().export(kind,branch,days,run_id)
    except ValueError as exc:raise HTTPException(400,str(exc)) from exc
    body=json.dumps(data,ensure_ascii=False,indent=2) if format=='json' else observations_csv(data)
    return Response(body,media_type='application/json' if format=='json' else 'text/csv; charset=utf-8',headers={'Content-Disposition':f'attachment; filename="wildtrack-{kind}.{format}"'})


# Xuất báo cáo đánh giá model thành JSON.
@app.get('/api/analytics/model/export')
def export_model_report():
    return Response(json.dumps(model_report(ROOT),ensure_ascii=False,indent=2),media_type='application/json',headers={'Content-Disposition':'attachment; filename="wildtrack-model-report.json"'})


class VideoSessionStart(BaseModel):
    filename: str = 'Video'
    model: str = MODEL_ID


# Tạo phiên phân loại frame trong lúc phát video.
@app.post('/api/video-session')
def start_video_session(payload: VideoSessionStart):
    predictor = _AsyncPredictor(_start_predictor_future(payload.model))
    store = analysis_store()
    run_id = store.start('video',Path(payload.filename).name,selected_scene_assets()['version'],{},dict(mode='playback_samples'))
    ident = uuid.uuid4().hex
    with video_sessions_lock:
        video_sessions[ident] = dict(predictor=predictor,store=store,run_id=run_id,sequence=0,frames={},closed=False,lock=threading.Lock())
    return {'id':ident,'analysis_run_id':run_id}


# Tìm phiên phân tích video theo mã định danh.
def find_video_session(ident):
    with video_sessions_lock:
        session=video_sessions.get(ident)
    if session is None:raise HTTPException(404,'Phiên video đã kết thúc')
    return session


# Áp dụng filter và phân loại frame video gửi lên.
@app.post('/api/video-session/{ident}/frame')
async def analyze_video_frame(ident: str, file: UploadFile = File(...), position: float = Form(...), config: str = Form('{}')):
    if not np.isfinite(position) or position < 0:raise HTTPException(400,'Thời điểm video không hợp lệ')
    session=find_video_session(ident)
    content=await file.read(25*1024*1024+1)
    if len(content)>25*1024*1024:raise HTTPException(413,'Frame vượt giới hạn 25 MB')
    cfg=settings(config)
    try:
        with Image.open(io.BytesIO(content)) as im:
            im.load(); frame=np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
        processed=apply_filters(frame,cfg,fixed_canvas=True)
    except (OSError, ValueError, Image.DecompressionBombError, UnidentifiedImageError) as exc:
        raise HTTPException(400,f'Không đọc được frame: {exc}') from exc
    # Chạy suy luận cho frame và lưu kết quả của phiên.
    def analyze():
        predictor=session['predictor']
        predictor.wait_ready()
        with predictor_lock:
            original=predictor.predict(frame)
        with session['lock']:
            if session['closed']:return None
            seq=session['sequence'];session['sequence']+=1
            session['store'].record(session['run_id'],seq,'original',dict(original,class_names=predictor.classes),position)
            session['frames'][seq]=(content,position)
            if len(session['frames'])>24:session['frames'].pop(next(iter(session['frames'])))
        return dict(frame_seq=seq,video_time=position,frame_width=frame.shape[1],frame_height=frame.shape[0],
                    original=original,classes=predictor.classes,
                    original_image=encode_png(annotate_detections(frame,original)),
                    original_raw=encode_png(frame),processed_image=encode_png(processed))
    result=await run_in_threadpool(analyze)
    if result is None:raise HTTPException(409,'Phiên video đã kết thúc')
    return result


# Phân loại lại frame sau khi chỉnh filter.
@app.post('/api/video-session/{ident}/frame/{seq}/processed')
async def classify_processed_video_frame(ident: str, seq: int, config: str = Form('{}'), file: UploadFile | None = File(None)):
    session=find_video_session(ident);cfg=settings(config)
    with session['lock']:
        saved=session['frames'].get(seq)
        if session['closed']:raise HTTPException(404,'Phiên video đã kết thúc')
        if saved is None and file is not None:
            with session['store'].connect() as db:
                row=db.execute('SELECT position FROM observations WHERE run_id=? AND sample_key=? AND branch=?',(session['run_id'],str(seq),'original')).fetchone()
            if row is not None:saved=(None,row['position'])
        if saved is None:raise HTTPException(404,'Frame không còn trong phiên video')
    content,position=saved
    if content is None:
        content=await file.read(25*1024*1024+1)
        if len(content)>25*1024*1024:raise HTTPException(413,'Frame vượt giới hạn 25 MB')
    # Chạy suy luận cho frame và lưu kết quả của phiên.
    def analyze():
        try:
            with Image.open(io.BytesIO(content)) as im:
                im.load();frame=np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
        except (OSError, ValueError, Image.DecompressionBombError, UnidentifiedImageError) as exc:
            raise HTTPException(400, f'Không đọc được frame: {exc}') from exc
        filtered=apply_filters(frame,cfg,fixed_canvas=True)
        predictor=session['predictor'];predictor.wait_ready()
        with predictor_lock:prediction=predictor.predict(filtered)
        with session['lock']:
            if session['closed']:return None
            session['store'].record(session['run_id'],seq,'processed',dict(prediction,class_names=predictor.classes,filter_config=asdict(cfg)),position,replace=True)
        return dict(prediction=prediction,image=encode_png(annotate_detections(filtered,prediction)))
    result=await run_in_threadpool(analyze)
    if result is None:raise HTTPException(409,'Phiên video đã kết thúc')
    return result


# Đóng phiên video và hoàn tất lịch sử phân tích.
@app.post('/api/video-session/{ident}/stop')
def stop_video_session(ident: str):
    session=find_video_session(ident)
    with session['lock']:
        if not session['closed']:
            session['closed']=True
            session['store'].finish(session['run_id'],'complete')
    with video_sessions_lock:video_sessions.pop(ident,None)
    return {'state':'complete'}


# Tạo tác vụ xuất video và tùy chọn phân loại frame.
@app.post('/api/video')
async def start_video(file: UploadFile = File(...), config: str = Form('{}'), classify: bool = Form(False), stride: int = Form(15), window: int = Form(5), model: str = Form(MODEL_ID)):
    if not 1<=stride<=300 or not 1<=window<=60: raise HTTPException(400,'Thông số video không hợp lệ')
    cfg=settings(config)
    predictor_model=_AsyncPredictor(_start_predictor_future(model)) if classify else None
    cache=ROOT/'data/video_jobs'; cache.mkdir(parents=True,exist_ok=True)
    ident=uuid.uuid4().hex; source=cache/(ident+'-input.mp4'); destination=cache/(ident+'-output.mp4')
    size=0
    try:
        with source.open('wb') as f:
            while chunk:=await file.read(1024*1024):
                size+=len(chunk)
                if size>500*1024*1024: raise HTTPException(413,'Video vượt giới hạn 500 MB')
                f.write(chunk)
    except Exception:
        source.unlink(missing_ok=True)
        raise
    store=analysis_store();run_id=store.start('video',Path(file.filename or 'Video').name,selected_scene_assets()['version'],asdict(cfg),dict(stride=stride,window=window,classify=classify))
    job={'id':ident,'analysis_run_id':run_id,'state':'running','progress':{'frames':0,'total':0,'phase':'loading_model' if classify else 'processing'},'error':None,'cancel':threading.Event(),'source':source,'output':destination}
    with jobs_lock: jobs[ident]=job
    # Thực thi tác vụ video nền và cập nhật tiến độ.
    def run():
        # Lưu kết quả phân loại của frame video.
        def save_frame(index,position,branch,prediction):store.record(run_id,index,branch,dict(prediction,class_names=predictor_model.classes),position)
        iterator=None
        try:
            if predictor_model:
                predictor_model.wait_ready()
            if job['cancel'].is_set():
                job['state']='cancelled'
                return
            job['progress']={'frames':0,'total':0,'phase':'processing'}
            iterator=process_video(source,destination,cfg,predictor_model,stride,window,on_prediction=save_frame,inference_lock=predictor_lock)
            for progress in iterator:
                # Preserve the last classified frame while intervening frames are processed.
                if 'predictions' not in progress and job['progress'] and 'predictions' in job['progress']:
                    for field in ('predictions','frame_index','timestamp'):
                        progress[field]=job['progress'][field]
                job['progress']=progress
                if progress['complete']: job['state']='complete'; break
                if job['cancel'].is_set(): job['state']='cancelled'; break
        except Exception as exc:
            job['state']='error';job['error']=str(exc)
        finally:
            if iterator is not None:iterator.close()
            source.unlink(missing_ok=True)
            summary={key:value for key,value in (job['progress'] or {}).items() if key != 'predictions'}
            store.finish(run_id,job['state'],summary if job['state']=='complete' else dict(error=job['error']))
    threading.Thread(target=run,daemon=True).start()
    return {'id':ident,'analysis_run_id':run_id}


# Tìm tác vụ xử lý video theo mã định danh.
def find_job(ident):
    with jobs_lock: job=jobs.get(ident)
    if not job: raise HTTPException(404,'Không tìm thấy tác vụ video')
    return job


# Trả tiến độ và lỗi của tác vụ xuất video.
@app.get('/api/video/{ident}')
def video_status(ident: str):
    job=find_job(ident)
    return {key:job[key] for key in ('id','analysis_run_id','state','progress','error')}


# Yêu cầu hủy tác vụ xuất video.
@app.post('/api/video/{ident}/cancel')
def cancel_video(ident: str):
    job=find_job(ident);job['cancel'].set()
    return {'state':job['state']}


# Trả file MP4 khi tác vụ xuất đã hoàn tất.
@app.get('/api/video/{ident}/download')
def download_video(ident: str):
    job=find_job(ident)
    if job['state']!='complete' or not job['output'].exists(): raise HTTPException(409,'Video chưa sẵn sàng')
    return FileResponse(job['output'],media_type='video/mp4',filename='wildtrack-comparison.mp4')


app.mount('/', StaticFiles(directory=ROOT/'web', html=True), name='web')
