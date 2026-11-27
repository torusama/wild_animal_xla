"""Run dataset stages from the notebook without rebuilding the SQLite index."""
import argparse
import json
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path


def download(env, limit=None, workers=8):
    """Bounded concurrent HTTP requests with one coordinator writing the resume log."""
    plan=env['pd'].read_csv(env['PLAN_PATH'],dtype={'id':str,'camera':str,'seq':str,'group_id':str},keep_default_na=False)
    # Visit each class before consuming its reserve, useful for a short smoke run.
    plan['visit_rank']=plan.groupby('class_slug').cumcount()
    plan=plan.sort_values('visit_rank',kind='stable')
    records=env['read_log']()
    stage=env['STAGE'];used=sum(p.stat().st_size for p in stage.glob('*.jpg'))
    pending_rows=[]
    for row in plan.itertuples(index=False):
        target=stage/row.local_name
        if records.get(row.id,{}).get('status')=='ok' and target.exists() and env['file_sha256'](target)==records[row.id].get('sha256'):
            continue
        pending_rows.append(row)
        if limit is not None and len(pending_rows)>=limit: break
    local=threading.local();sessions=[];guard=threading.Lock()
    def fetch(row):
        if not hasattr(local,'session'):
            local.session=env['session_with_retry']()
            with guard: sessions.append(local.session)
        target=stage/row.local_name
        previous=target.stat().st_size if target.exists() else 0
        try:
            record=env['fetch_image'](local.session,row)
        except (env['requests'].RequestException,OSError,ValueError,env['Image'].DecompressionBombError) as exc:
            record={'id':row.id,'status':'error','error':str(exc)[:500]}
        return record,(target.stat().st_size-previous if target.exists() else 0)
    iterator=iter(pending_rows)
    futures={}; exhausted=False
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool, env['LOG'].open('a',encoding='utf-8') as log, env['tqdm'](total=len(pending_rows),desc='Selected images') as bar:
            while futures or not exhausted:
                while len(futures)<workers and not exhausted:
                    # Reserve a worst-case raw download per active request before scheduling.
                    reserve=env['MAX_IMAGE_BYTES']*workers
                    if used+reserve>=env['MAX_STAGING_BYTES'] or env['shutil'].disk_usage(stage).free<env['MIN_FREE_BYTES']+reserve:
                        exhausted=True;print('Disk limit: stop scheduling; preserve completed downloads.')
                        break
                    row=next(iterator,None)
                    if row is None: exhausted=True;break
                    futures[pool.submit(fetch,row)]=row.id
                if not futures: break
                done,_=wait(futures,return_when=FIRST_COMPLETED)
                for future in done:
                    record,delta=future.result();used+=delta
                    log.write(json.dumps(record)+'\n');log.flush()
                    records[record['id']]=record
                    del futures[future];bar.update(1)
    finally:
        for session in sessions: session.close()
    print(env['pd'].Series([r['status'] for r in records.values()]).value_counts())


def load_context(root):
    os.environ['WILDTRACK_ROOT'] = str(root)
    notebook = json.loads((root / 'notebooks/prepare_dataset.ipynb').read_text(encoding='utf-8'))
    def source(needle):
        matches = [''.join(c['source']) for c in notebook['cells']
                   if c['cell_type']=='code' and needle in ''.join(c['source'])]
        if len(matches)!=1: raise ValueError('Notebook stage is ambiguous: '+needle)
        return matches[0]
    cells = {2:source('def find_working_root()'),4:source('def session_with_retry()'),
             6:source('def file_sha256(path)'),11:source('LION_SOURCE_IDS ='),
             13:source('def build_plan(ids)'),15:source('def fetch_image(session,row)'),
             17:source("REVIEW=MAN/'review.csv'"),20:source('def finalize_dataset()')}
    env = {}
    exec(cells[2], env)
    if not env['DB'].exists():
        raise FileNotFoundError('Run notebook metadata/index cells first.')
    env['conn'] = sqlite3.connect(env['DB'])
    env['audit'] = env['pd'].read_csv(env['OUT'] / 'class_audit.csv')
    env['fingerprint'] = json.loads((env['META'] / 'index_fingerprint.json').read_text())
    env['sql'] = lambda query, params=(): env['pd'].read_sql_query(query, env['conn'], params=params)
    # Load helpers, excluding the metadata build and audit execution.
    helpers = cells[6].split('fingerprint =', 1)[0]
    exec(helpers, env)
    retry = cells[4].split('def fetch_metadata', 1)[0]
    exec(retry, env)
    exec(cells[11], env)
    return env, cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['plan', 'download', 'review', 'finalize'])
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--limit', type=int, help='Download at most this many pending images this run.')
    parser.add_argument('--workers',type=int,default=8,choices=range(1,9))
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    env, cells = load_context(args.root.resolve())
    try:
        env['APPROVE_PLAN'] = True
        if args.stage != 'plan' and not (env['MAN'] / 'download_plan.csv').exists():
            raise FileNotFoundError('Create and inspect the plan before downloading.')
        exec(cells[13], env)
        env['DOWNLOAD_IMAGES'] = False
        env['DOWNLOAD_LIMIT'] = args.limit
        exec(cells[15], env)
        if args.stage == 'download': download(env,args.limit,args.workers)
        if args.stage in ('download', 'review', 'finalize'):
            exec(cells[17], env)
        if args.stage == 'finalize':
            env['FINALIZE'] = True
            exec(cells[20], env)
    finally:
        env['conn'].close()


if __name__ == '__main__':
    main()
