"""Read an authorized network stream and classify the most recent frame only."""
import base64
from dataclasses import asdict
import io
import math
import threading
import time
from urllib.parse import urlsplit

import cv2
import numpy as np
from PIL import Image

from .filters import apply_filters, has_geometric_changes
from wildtrack.classification.detection import annotate_detections


class StreamResolutionError(Exception):
    """A safe, user-facing stream resolution error without signed URLs."""
    # Khởi tạo dữ liệu và cấu hình cho đối tượng.
    def __init__(self, message, source_type=None):
        super().__init__(message)
        self.source_type = source_type


# Kiểm tra URL có thuộc nguồn YouTube hay không.
def is_youtube_url(url):
    host = (urlsplit(url).hostname or '').lower().rstrip('.')
    return host in ('youtube.com', 'www.youtube.com', 'm.youtube.com', 'music.youtube.com', 'youtu.be', 'www.youtu.be')


# Tìm URL phát trực tiếp từ nguồn được cung cấp.
def resolve_stream_url(url, *, with_metadata=False):
    """Resolve a public YouTube page to a playable HLS video URL."""
    if not is_youtube_url(url):
        return (url, 'stream') if with_metadata else url
    try:
        import yt_dlp
    except ImportError as exc:
        raise StreamResolutionError('Thiếu yt-dlp. Chạy lại lệnh setup để cài thư viện.') from exc

    class QuietLogger:
        # Bỏ qua thông báo debug không cần hiện trên giao diện.
        def debug(self, message): pass
        # Nhận cảnh báo từ bộ đọc nguồn video.
        def warning(self, message): pass
        # Nhận lỗi từ bộ đọc nguồn video.
        def error(self, message): pass

    options = {'quiet':True, 'no_warnings':True, 'noplaylist':True, 'skip_download':True,
               'socket_timeout':10, 'retries':1, 'extractor_retries':1,
               'js_runtimes':{'node':{}}, 'logger':QuietLogger()}
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        raise StreamResolutionError('Không lấy được livestream YouTube công khai. Kiểm tra link và kết nối mạng.') from exc
    if not info:
        raise StreamResolutionError('Không đọc được thông tin video YouTube.')
    if info.get('live_status') == 'is_live' or info.get('is_live') is True:
        source_type = 'live'
    elif info.get('live_status') in ('not_live','was_live'):
        source_type = 'recorded'
    else:
        raise StreamResolutionError('Video YouTube này hiện không phát trực tiếp hoặc không truy cập công khai được.')
    candidates = [f for f in info.get('formats', [])
                  if f.get('protocol') in ('m3u8', 'm3u8_native')
                  and f.get('vcodec') not in (None, 'none') and f.get('url')
                  and isinstance(f.get('height'), (int, float))]
    if not candidates:
        raise StreamResolutionError('YouTube không cung cấp luồng HLS phù hợp cho video này.')
    smaller = [f for f in candidates if f['height'] <= 720]
    selected = max(smaller, key=lambda f: (f['height'], str(f.get('vcodec', '')).startswith('avc'))) if smaller else min(candidates, key=lambda f: f['height'])
    result = validate_stream_url(selected['url'])
    return (result, source_type) if with_metadata else result


# Kiểm tra định dạng và giao thức URL stream.
def validate_stream_url(url):
    if len(url) > 2048 or any(ord(c) < 32 or ord(c) == 127 for c in url):
        raise ValueError('Đường dẫn stream không hợp lệ')
    try:
        parsed = urlsplit(url)
        if parsed.scheme.lower() not in ('http', 'https', 'rtsp') or not parsed.hostname:
            raise ValueError('Chỉ hỗ trợ đường dẫn stream HTTP(S) hoặc RTSP')
        _ = parsed.port
    except ValueError as exc:
        raise ValueError('Đường dẫn stream không hợp lệ') from exc
    return url


# Mã hóa frame thành JPEG để gửi xem trước.
def encode_jpeg(image):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format='JPEG', quality=80)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


class PreviewTracker:
    """Carry recent detections forward with optical flow, dropping lost tracks."""
    # Khởi tạo bộ giữ vị trí khung trên preview.
    def __init__(self):
        self.result_seq = None
        self.previous_gray = None
        self.tracks = []
        self.captured_at = None

    # Xóa các vị trí đang theo dõi trên preview.
    def reset(self):
        self.result_seq = None
        self.previous_gray = None
        self.tracks = []
        self.captured_at = None

    # Cập nhật các vùng theo dõi từ frame mới.
    def update(self, frame, result, frame_time):
        full_height, full_width = frame.shape[:2]
        scale = min(1., 640 / max(full_width, full_height))
        size = (max(1, round(full_width * scale)), max(1, round(full_height * scale)))
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        if scale < 1:
            gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        if not result:
            self.reset()
            return frame
        if result['frame_seq'] != self.result_seq:
            self.reset()
            self.result_seq = result['frame_seq']
            self.captured_at = result.get('captured_at')
            data = base64.b64decode(result['original_image'].split(',', 1)[1])
            self.previous_gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            if self.previous_gray is not None and self.previous_gray.shape == (full_height, full_width) and scale < 1:
                self.previous_gray = cv2.resize(self.previous_gray, size, interpolation=cv2.INTER_AREA)
            if self.previous_gray is None or self.previous_gray.shape != gray.shape:
                self.reset()
                return frame
            self.tracks = [dict(d) for d in result['original'].get('detections', [])]
        # A slower CPU detector may finish after the former 3s expiry already passed.
        # Allow a short tracking interval after inference, with a hard 10s age cap.
        latency=result.get('processing_ms',0)
        latency=latency/1000 if isinstance(latency,(int,float)) and math.isfinite(latency) and latency>=0 else 0.
        max_age=min(10.,max(3.,latency+3.))
        if self.captured_at is None or frame_time is None or frame_time < self.captured_at or frame_time - self.captured_at > max_age:
            self.reset()
            return frame
        if not self.tracks:
            self.previous_gray = gray
            return frame
        if cv2.absdiff(self.previous_gray, gray).mean() < 0.8:
            self.previous_gray = gray
            return annotate_detections(frame, {'detections': self.tracks})
        tracked = []
        height, width = gray.shape
        for detection in self.tracks:
            x1, y1, x2, y2 = [round(v * scale) for v in detection['box']]
            x1, x2 = max(0, x1), min(width, x2)
            y1, y2 = max(0, y1), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            mask = np.zeros(gray.shape, dtype=np.uint8)
            mask[y1:y2, x1:x2] = 255
            points = cv2.goodFeaturesToTrack(self.previous_gray, maxCorners=40, qualityLevel=.02,
                                             minDistance=5, mask=mask)
            if points is None or len(points) < 4:
                continue
            moved, status, _ = cv2.calcOpticalFlowPyrLK(self.previous_gray, gray, points, None,
                                                        winSize=(21, 21), maxLevel=3)
            if moved is None or status is None:
                continue
            returned, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, self.previous_gray, moved, None,
                                                                 winSize=(21, 21), maxLevel=3)
            if returned is None or back_status is None:
                continue
            good = ((status.ravel() == 1)
                    & (back_status.ravel() == 1)
                    & (np.linalg.norm(returned - points, axis=2).ravel() < 2))
            if good.sum() < 4 or good.sum() < len(points) * .4:
                continue
            dx, dy = np.median((moved - points).reshape(-1, 2)[good], axis=0)
            if not np.isfinite([dx, dy]).all() or abs(dx) > width * .2 or abs(dy) > height * .2:
                continue
            box = [max(0, min(width, round(x1 + dx))), max(0, min(height, round(y1 + dy))),
                   max(0, min(width, round(x2 + dx))), max(0, min(height, round(y2 + dy)))]
            if box[2] > box[0] and box[3] > box[1]:
                tracked.append(dict(detection, box=[round(v / scale) for v in box]))
        self.previous_gray = gray
        self.tracks = tracked
        return annotate_detections(frame, {'detections': tracked})


class LiveSession:
    """One decoder plus one inference worker; no queued historical frames."""
    # Khởi tạo trạng thái, bộ đọc và bộ xử lý livestream.
    def __init__(self, url, config, predictor, predictor_lock, *, capture_factory=None):
        self.url = validate_stream_url(url)
        self.config = config
        self.predictor = predictor
        self.predictor_lock = predictor_lock
        self.capture_factory = capture_factory or self._open_capture
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.frame_event = threading.Event()
        self.state = 'connecting'
        self.error = None
        self.source_type = None
        self.latest = None
        self.latest_seq = 0
        self.latest_received_at = None
        self.latest_video_time = None
        self.requested_video_time = None
        self.config_version = 0
        self.connection_version = 0
        self.result = None
        self.last_client_poll = time.monotonic()
        self.analysis_sink=None
        self.analysis_finish=None
        self.analysis_run_id=None
        self.storage_error=None
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.worker = threading.Thread(target=self._process, daemon=True)

    # Mở nguồn video và cấu hình bộ đệm đọc.
    @staticmethod
    def _open_capture(url):
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 15000]
        return cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)

    # Khởi động các luồng đọc và xử lý livestream.
    def start(self):
        self.reader.start()
        self.worker.start()

    # Dừng các luồng và giải phóng phiên livestream.
    def stop(self):
        self.stop_event.set()
        self.frame_event.set()
        with self.lock:
            self.state = 'stopped'
            self.latest = None
            self.result = None
        if self.analysis_finish:self.analysis_finish('stopped')

    # Thay filter và tăng phiên bản cấu hình của stream.
    def update_config(self, config):
        with self.lock:
            self.config = config
            self.config_version += 1
            self.result = None
            if self.latest is not None:
                self.latest_seq += 1
                self.frame_event.set()

    # Trả trạng thái hiện tại của tài nguyên hoặc phiên xử lý.
    def status(self):
        ready_fn = getattr(self.predictor, 'ready', None)
        model_ready = bool(ready_fn()) if callable(ready_fn) else True
        with self.lock:
            self.last_client_poll = time.monotonic()
            return {'state':self.state, 'error':self.error, 'result':self.result, 'source_type':self.source_type,
                    'has_frame':self.latest is not None, 'model_ready':model_ready,
                    'analysis_run_id':self.analysis_run_id,'storage_error':self.storage_error}

    # Đồng bộ thời điểm phát video với phiên backend.
    def update_video_time(self, position):
        with self.lock:
            if self.source_type == 'recorded':
                if not math.isfinite(position) or position < 0 or position > 604800:
                    raise ValueError('Thời điểm video không hợp lệ')
                self.requested_video_time = position

    # Phát liên tục frame xem trước khi phiên còn hoạt động.
    def preview_frames(self):
        """Stream source frames and track recent detections between inferences."""
        previous = 0
        tracker = PreviewTracker()
        while not self.stop_event.is_set():
            with self.lock:
                state = self.state
                seq = self.latest_seq
                result = self.result
                received_at = self.latest_received_at
                has_update = state in ('live', 'recorded') and self.latest is not None and (
                    seq != previous or (result is not None and result.get('frame_seq') != tracker.result_seq)
                )
                frame = self.latest.copy() if has_update else None
            if state in ('stopped', 'error'):
                break
            if state not in ('live', 'recorded'):
                tracker.reset()
            if frame is not None:
                shown = tracker.update(frame, result, received_at)
                ok, jpeg = cv2.imencode('.jpg', cv2.cvtColor(shown, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n'
                    previous = seq
            self.stop_event.wait(.03)

    # Đọc frame mới và kết nối lại khi nguồn bị gián đoạn.
    def _read(self):
        failures = 0
        resolution_error = None
        while not self.stop_event.is_set() and failures < 3:
            capture = None
            began = time.monotonic()
            try:
                with self.lock:
                    if self.stop_event.is_set(): break
                    self.state = 'connecting' if failures == 0 else 'reconnecting'
                    self.result = None
                    self.latest = None
                    self.connection_version += 1
                resolved, source_type = resolve_stream_url(self.url, with_metadata=True)
                if self.stop_event.is_set(): break
                with self.lock:
                    self.source_type = source_type
                capture = self.capture_factory(resolved)
                if not capture.isOpened():
                    raise OSError('Cannot open stream')
                if source_type != 'recorded' and hasattr(capture, 'set'):
                    try:
                        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                fps = 0.0
                if source_type != 'recorded' and hasattr(capture, 'get'):
                    try:
                        raw_fps = capture.get(cv2.CAP_PROP_FPS)
                        if isinstance(raw_fps, (int, float)) and math.isfinite(raw_fps) and 1 <= raw_fps <= 60:
                            fps = float(raw_fps)
                    except Exception:
                        fps = 0.0
                frame_interval = (0.85 / fps) if fps > 0 else 0.0
                next_frame_at = time.monotonic()
                last_video_time = None
                while not self.stop_event.is_set():
                    target = None
                    if source_type == 'recorded':
                        with self.lock:
                            target = self.requested_video_time
                        if target is None or (last_video_time is not None and abs(target-last_video_time)<0.7):
                            self.stop_event.wait(.15)
                            continue
                        advanced = False
                        if (last_video_time is not None and 0 < target - last_video_time < 5.0
                                and hasattr(capture, 'grab') and hasattr(capture, 'get')):
                            deadline = time.monotonic() + 1.5
                            for _ in range(180):
                                if self.stop_event.is_set() or time.monotonic() > deadline:
                                    break
                                if not capture.grab():
                                    break
                                cur_sec = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                                if math.isfinite(cur_sec) and cur_sec >= target - 0.12:
                                    advanced = True
                                    break
                        if not advanced:
                            if not capture.set(cv2.CAP_PROP_POS_MSEC, target*1000):
                                raise OSError('Cannot seek recorded video')
                    elif frame_interval > 0:
                        wait = next_frame_at - time.monotonic()
                        if wait > 0:
                            self.stop_event.wait(wait)
                            if self.stop_event.is_set():
                                break
                        next_frame_at = max(next_frame_at + frame_interval, time.monotonic())
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        break
                    video_time = None
                    if source_type == 'recorded':
                        video_time = capture.get(cv2.CAP_PROP_POS_MSEC)/1000
                        if not math.isfinite(video_time) or abs(video_time-target)>3:
                            raise OSError('Recorded video seek did not reach requested timestamp')
                        last_video_time = target
                        with self.lock:
                            if self.requested_video_time is not None and abs(self.requested_video_time-target)>10:
                                continue
                    height, width = frame.shape[:2]
                    if max(width, height) > 1280:
                        factor = 1280 / max(width, height)
                        frame = cv2.resize(frame, (max(1, round(width*factor)), max(1, round(height*factor))), interpolation=cv2.INTER_AREA)
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    with self.lock:
                        if self.stop_event.is_set(): break
                        self.latest = frame
                        self.latest_seq += 1
                        self.latest_received_at = time.time()
                        self.latest_video_time = video_time
                        self.state = 'recorded' if source_type == 'recorded' else 'live'
                    self.frame_event.set()
            except StreamResolutionError as exc:
                resolution_error = str(exc)
                with self.lock:
                    self.source_type = exc.source_type
                failures = 3
            except Exception:
                # Do not log the URL: camera addresses may include credentials.
                pass
            finally:
                if capture is not None:
                    capture.release()
            if self.stop_event.is_set():
                break
            failures = 3 if resolution_error else (1 if time.monotonic() - began >= 30 else failures + 1)
            with self.lock:
                self.state = 'reconnecting'
                self.latest = None
                self.result = None
            self.stop_event.wait(1)
        if not self.stop_event.is_set():
            with self.lock:
                self.state = 'error'
                self.error = resolution_error or 'Không kết nối hoặc đọc được stream sau 3 lần thử.'
                self.latest = None
                self.result = None
            self.frame_event.set()
            if self.analysis_finish:self.analysis_finish('error')

    # Xử lý và phân loại frame mới nhất của stream.
    def _process(self):
        processed_seq = 0
        previous_result_time = None
        consecutive_errors = 0
        while not self.stop_event.is_set():
            self.frame_event.wait(.25)
            self.frame_event.clear()
            with self.lock:
                expired = time.monotonic() - self.last_client_poll > 30
                if self.state == 'error': break
                if expired:
                    self.state = 'stopped'
                    self.latest = None
                    self.result = None
                    self.stop_event.set()
                    if self.analysis_finish:self.analysis_finish('interrupted')
                    break
                if self.latest is None or self.latest_seq == processed_seq: continue
                frame = self.latest.copy()
                seq = self.latest_seq
                captured_at = self.latest_received_at
                video_time = self.latest_video_time
                config = self.config
                config_version = self.config_version
                connection_version = self.connection_version
            start = time.perf_counter()
            try:
                wait_ready = getattr(self.predictor, 'wait_ready', None)
                if callable(wait_ready):
                    wait_ready()
                filtered = apply_filters(frame, config, fixed_canvas=True)
                with self.predictor_lock:
                    original = self.predictor.predict(frame)
                    if config == type(config)():
                        processed = original
                    else:
                        predict_with_proposals = getattr(self.predictor, 'predict_with_proposals', None)
                        if callable(predict_with_proposals) and not has_geometric_changes(config):
                            processed = predict_with_proposals(
                                filtered, original.get('detections', []))
                        else:
                            processed = self.predictor.predict(filtered)
                now = time.perf_counter()
                observed_fps = 1 / (now-previous_result_time) if previous_result_time is not None and now > previous_result_time else None
                result = {'original_image':encode_jpeg(frame), 'processed_image':encode_jpeg(filtered),
                          'original':original, 'processed':processed, 'classes':self.predictor.classes,
                          'frame_width':int(frame.shape[1]), 'frame_height':int(frame.shape[0]),
                          'processing_ms':(time.perf_counter()-start)*1000, 'processed_fps':observed_fps,
                          'frame_seq':seq, 'captured_at':captured_at, 'video_time':video_time,
                          'filter_config':asdict(config),'config_version':config_version}
                if 'detections' in original:
                    result['original_annotated'] = encode_jpeg(annotate_detections(frame, original))
                    result['processed_annotated'] = encode_jpeg(annotate_detections(filtered, processed))
                consecutive_errors = 0
            except Exception as exc:
                consecutive_errors += 1
                detail = getattr(exc, 'detail', None)
                if detail or consecutive_errors >= 3:
                    self.stop_event.set()
                    with self.lock:
                        self.state = 'error'
                        self.error = detail if isinstance(detail, str) else 'Không xử lý hoặc phân loại được frame. Kiểm tra model và bộ lọc.'
                        self.latest = None
                        self.result = None
                    if self.analysis_finish:self.analysis_finish('error')
                    break
                # Transient error — skip this frame and try the next one.
                processed_seq = seq
                self.stop_event.wait(.5)
                continue
            published=False
            with self.lock:
                position_ok = video_time is None or self.requested_video_time is None or abs(video_time-self.requested_video_time)<=10
                if self.state in ('live','recorded') and position_ok and not self.stop_event.is_set() and config_version == self.config_version and connection_version == self.connection_version:
                    self.result = result
                    previous_result_time = now
                    published=True
            if published and self.analysis_sink:
                try:
                    self.analysis_sink(result)
                    self.storage_error=None
                except Exception:
                    self.storage_error='Không lưu được thống kê phiên. Kiểm tra dung lượng ổ đĩa.'
            processed_seq = seq
            # Avoid flooding the local CPU; newer frames replace older ones.
            self.stop_event.wait(.15)
