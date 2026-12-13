#!/usr/bin/env python3
# Measure-only: assumes a running server + built DB ft2_threads_ab. Sets
# fulltext2_threads_search, warms (cold-load bakes the value), times the workload.
import argparse, json, time, pymysql
DB="ft2_threads_ab"
ap=argparse.ArgumentParser()
ap.add_argument("--config",required=True); ap.add_argument("--data",required=True)
ap.add_argument("--threads",type=int,required=True); ap.add_argument("--k",type=int,default=1000)
a=ap.parse_args()
cfg=json.load(open(a.config))
q=[x for x in json.load(open(a.data+".queries.json")) if x.get("nterms",1)>1]
def esc(s): return s.replace("\\","\\\\").replace("'","''")
c=pymysql.connect(host=cfg["host"],port=cfg["port"],user=cfg["user"],password=cfg["password"],autocommit=True)
cur=c.cursor()
cur.execute("SET experimental_fulltext2_index=1")
cur.execute(f"SET fulltext2_threads_search={a.threads}")
cur.execute(f"USE `{DB}`")
# warm-up (cold-loads + bakes threads)
cur.execute(f"SELECT id FROM t WHERE MATCH(body) AGAINST('{esc(q[0]['terms'])}' IN BM25 MODE) LIMIT {a.k}"); cur.fetchall()
lats=[]; total_rows=0
for qd in q:
    sql=f"SELECT id FROM t WHERE MATCH(body) AGAINST('{esc(qd['terms'])}' IN BM25 MODE) LIMIT {a.k}"
    t=time.time(); cur.execute(sql); rows=cur.fetchall(); lats.append((time.time()-t)*1000); total_rows+=len(rows)
c.close()
lats.sort()
p=lambda pc: lats[min(len(lats)-1,int(len(lats)*pc/100))]
print(f"threads={a.threads:<3} n={len(lats)} avg={sum(lats)/len(lats):7.1f}ms p50={p(50):7.1f}ms p95={p(95):7.1f}ms p99={p(99):7.1f}ms rows/q={total_rows/len(lats):.0f}",flush=True)
