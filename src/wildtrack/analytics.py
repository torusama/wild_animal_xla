"""Persistent, local analysis runs. Predictions are observations, not ground truth."""
from collections import Counter
from contextlib import contextmanager
from datetime import datetime,timezone,timedelta
import csv
import io
import json
import math
from pathlib import Path
import sqlite3
import uuid

import numpy as np

MODEL_ID='wildtrack'
MODEL_NAME='WildTrack Vision'


# Lấy thời điểm UTC để ghi lịch sử phân tích.
def utcnow():return datetime.now(timezone.utc).isoformat()


class AnalysisStore:
    # Khởi tạo nơi lưu lịch sử phân tích SQLite.
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS runs (
                  id TEXT PRIMARY KEY, kind TEXT NOT NULL, source TEXT NOT NULL,
                  model_version TEXT NOT NULL, created_at TEXT NOT NULL, finished_at TEXT,
                  state TEXT NOT NULL, config TEXT NOT NULL, metadata TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS observations (
                  run_id TEXT NOT NULL REFERENCES runs(id), sample_key TEXT NOT NULL,
                  branch TEXT NOT NULL, observed_at TEXT NOT NULL, position REAL,
                  class_name TEXT NOT NULL, status TEXT NOT NULL, confidence REAL NOT NULL,
                  inference_ms REAL NOT NULL, box_count INTEGER NOT NULL, payload TEXT NOT NULL,
                  PRIMARY KEY(run_id,sample_key,branch));
                CREATE INDEX IF NOT EXISTS runs_created ON runs(created_at);
                CREATE INDEX IF NOT EXISTS observations_run ON observations(run_id,branch);
            ''')

    # Mở kết nối SQLite và đóng sau khi dùng.
    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=20)
        try:
            db.execute('PRAGMA foreign_keys=ON');db.row_factory=sqlite3.Row
            with db:yield db
        finally:db.close()

    # Tạo bản ghi cho một lần phân tích mới.
    def start(self,kind,source,version,config,metadata=None):
        if kind not in ('image','video','live'):raise ValueError('Invalid analysis kind')
        ident=uuid.uuid4().hex
        with self.connect() as db:
            db.execute('INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?)',(ident,kind,str(source)[:500],version,utcnow(),None,'running',json.dumps(config),json.dumps(metadata or {})))
        return ident

    # Đánh dấu các lần chạy bị gián đoạn trước đó.
    def recover_interrupted(self):
        with self.connect() as db:
            db.execute("UPDATE runs SET state='interrupted',finished_at=? WHERE state='running'",(utcnow(),))

    # Hoàn tất lần phân tích và cập nhật metadata.
    def finish(self,ident,state='complete',metadata=None):
        with self.connect() as db:
            row=db.execute('SELECT metadata FROM runs WHERE id=?',(ident,)).fetchone()
            if not row:return
            merged=json.loads(row['metadata']);merged.update(metadata or {})
            db.execute('UPDATE runs SET state=?,finished_at=?,metadata=? WHERE id=?',(state,utcnow(),json.dumps(merged),ident))

    # Lưu một dự đoán theo frame và nhánh xử lý.
    def record(self,ident,key,branch,prediction,position=None,*,replace=False):
        status=prediction.get('status','uncertain' if prediction.get('is_unknown') else 'classified')
        label=prediction.get('class_name','Unknown')
        if status!='classified':label='Unknown' if status!='no_detection' else 'No detection'
        confidence=float(prediction.get('confidence',0));latency=float(prediction.get('inference_ms',0))
        if not math.isfinite(confidence) or not math.isfinite(latency):raise ValueError('Non-finite prediction metric')
        with self.connect() as db:
            db.execute(('INSERT OR REPLACE' if replace else 'INSERT OR IGNORE')+' INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                       (ident,str(key),branch,utcnow(),position,label,status,confidence,latency,len(prediction.get('detections',[])),json.dumps(prediction,ensure_ascii=False,allow_nan=False)))

    # Đọc lịch sử theo loại, nhánh và khoảng thời gian.
    def read(self,kind='all',branch='original',days=0,run_id=None):
        if kind not in ('all','image','video','live') or branch not in ('original','processed','all'):raise ValueError('Invalid analysis filter')
        clauses=[];params=[]
        if kind!='all':clauses.append('r.kind=?');params.append(kind)
        if run_id:clauses.append('r.id=?');params.append(run_id)
        if days:
            clauses.append('r.created_at>=?');params.append((datetime.now(timezone.utc)-timedelta(days=days)).isoformat())
        where=' WHERE '+' AND '.join(clauses) if clauses else ''
        with self.connect() as db:
            runs=[dict(r) for r in db.execute('SELECT r.* FROM runs r'+where+' ORDER BY r.created_at DESC',params)]
            observations=[dict(r) for r in db.execute('SELECT o.*,r.kind,r.source FROM observations o JOIN runs r ON r.id=o.run_id'+where+' ORDER BY o.observed_at,o.sample_key',params)]
        for r in runs:r['config']=json.loads(r['config']);r['metadata']=json.loads(r['metadata'])
        if branch!='all':observations=[r for r in observations if r['branch']==branch]
        return runs,observations

    # Tổng hợp thống kê từ các dự đoán đã lưu.
    def summary(self,kind='all',branch='original',days=0,run_id=None):
        runs,rows=self.read(kind,branch,days,run_id)
        labels=Counter(r['class_name'] for r in rows if r['status']=='classified')
        statuses=Counter(r['status'] for r in rows)
        confidences=[r['confidence'] for r in rows if r['status']=='classified']
        latencies=[r['inference_ms'] for r in rows]
        histogram=np.histogram(confidences,bins=np.arange(0,101,10))[0].tolist()
        by_run=Counter(r['run_id'] for r in rows)
        for r in runs:r['samples']=by_run[r['id']]
        # Bounded plotted sample, with explicit indication when data is downsampled.
        step=max(1,math.ceil(len(rows)/400));plotted=rows[::step]
        comparison={}
        _,all_rows=self.read(kind,'all',days,run_id)
        pairs={}
        for row in all_rows:pairs.setdefault((row['run_id'],row['sample_key']),{})[row['branch']]=row
        paired=[p for p in pairs.values() if 'original' in p and 'processed' in p]
        if paired:
            comparison=dict(pairs=len(paired),changed=sum(p['original']['class_name']!=p['processed']['class_name'] for p in paired),
                            confidence_delta=float(np.mean([p['processed']['confidence']-p['original']['confidence'] for p in paired])),
                            branches=[dict(branch=b,mean_confidence=float(np.mean([p[b]['confidence'] for p in paired]))) for b in ('original','processed')])
        latest={}
        for row in all_rows[-20:]:latest[row['branch']]=dict(class_name=row['class_name'],status=row['status'],payload=json.loads(row['payload']))
        return dict(kind=kind,branch=branch,days=days,run_id=run_id,generated_at=utcnow(),
                    totals=dict(runs=len(runs),samples=len(rows),classified=statuses['classified'],unknown=statuses['uncertain'],no_detection=statuses['no_detection'],
                                mean_confidence=float(np.mean(confidences)) if confidences else None,
                                mean_latency_ms=float(np.mean(latencies)) if latencies else None,p95_latency_ms=float(np.percentile(latencies,95)) if latencies else None,
                                total_boxes=sum(r['box_count'] for r in rows)),
                    labels=[dict(label=k,count=v) for k,v in labels.most_common()],statuses=[dict(label=k,count=v) for k,v in statuses.items()],
                    confidence_histogram=dict(edges=list(range(0,101,10)),counts=histogram),comparison=comparison,latest=latest,
                    series=[{k:r[k] for k in ('run_id','sample_key','branch','observed_at','position','class_name','status','confidence','inference_ms','box_count','kind')} for r in plotted],
                    plotted_samples=len(plotted),series_downsample_step=step,runs=runs[:100],run_count=len(runs),
                    note='Không có ground truth cho lịch sử sử dụng. Confidence, tần suất nhãn và độ trễ không phải accuracy. Mặc định chỉ đếm nhánh gốc; frame video/live là mẫu suy luận, không phải toàn bộ frame phát.')

    # Chuẩn bị toàn bộ bản ghi để xuất dữ liệu.
    def export(self,kind='all',branch='original',days=0,run_id=None):
        runs,rows=self.read(kind,branch,days,run_id)
        return dict(schema=1,generated_at=utcnow(),runs=runs,observations=[dict(r,payload=json.loads(r['payload'])) for r in rows])


# Chuyển các dự đoán đã lưu thành dữ liệu CSV.
def observations_csv(data):
    out=io.StringIO();writer=csv.writer(out)
    fields=['run_id','sample_key','kind','source','branch','observed_at','position','class_name','status','confidence','inference_ms','box_count']
    writer.writerow(fields)
    for row in data['observations']:
        values=[row[k] for k in fields]
        # Spreadsheet strings beginning with formula markers must remain literal text.
        writer.writerow(["'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v for v in values])
    return '\ufeff'+out.getvalue()


# Đọc báo cáo của model đang được chọn.
def model_report(root):
    path=root/'models/model_report.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(name=MODEL_NAME,available=False)
