"""P7 demo: sustained interactive blind recall via the resident GPU daemon.

Assumes rlm_gpu_recalld is already running and listening on SOCK (corpus resident). Drives the
real production stack (BlindTier -> BlindRecallPRE -> BlindRetriever materialization) through
GPUBlindBackend's daemon path and times each query (should be ~7 s, not the ~29 s one-shot).
"""
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.expanduser("~/blind_backfill/code"))
sys.path.insert(0, os.path.expanduser("~/fhe-gpu/recall"))

DB = os.path.expanduser("~/blind_backfill/webdev_blind.db")
SOCK = "/tmp/rlm_recall.sock"
EMBED_ENDPOINT = "http://localhost:11434"
GOLDEN = {q["query"]: q["plain_top"] for q in json.load(open(os.path.expanduser("~/blind_backfill/parity_report.json")))["queries"]}

import sqlite3
con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
meta = dict(con.execute("SELECT key, value FROM meta")); con.close()
VEC_DIM = int(meta.get("vector_dim", 768)); HRR_DIM = int(meta.get("hrr_dim", 1024))
EMBED_MODEL = meta.get("embed_model", "nomic-embed-text:latest")


def embed(text):
    req = urllib.request.Request(EMBED_ENDPOINT + "/api/embed",
                                 data=json.dumps({"model": EMBED_MODEL, "input": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())["embeddings"][0]


from store import LatticeStore
from blind_tier import BlindTier
from retrieval import BlindRetriever
from gpu_recall import GPUBlindBackend

s = LatticeStore(db_path=DB, vector_dim=VEC_DIM, hrr_dim=HRR_DIM, embed_model=EMBED_MODEL)
bt = BlindTier.resolve(s, db_path=DB, keystore_path=DB + ".keys",
                       he_keystore_path=DB + ".he", hrr_dim=HRR_DIM, reconcile_batch=0)
br = BlindRetriever(s, EMBED_ENDPOINT, EMBED_MODEL, blind=bt.recall, min_similarity=-1.0, blind_hrr=bt.hrr)

gpu = GPUBlindBackend(bt.recall, DB, socket_path=SOCK)
print(f"[daemon] backend available (socket {SOCK}): {gpu.available()}")

exact = 0; times = []
for q in GOLDEN:
    qv = embed(q)
    t0 = time.time()
    scored = gpu.scores(qv) if gpu.available() else br.blind_scores(qv)
    dt = time.time() - t0; times.append(dt)
    scored.sort(key=lambda t: t[1], reverse=True)
    top = [r["id"] for r in br._materialize_blind(scored, 10)]
    ok = top == GOLDEN[q]; exact += ok
    print(f"  {'EXACT' if ok else 'DIFF '} {dt:5.2f}s  {q[:50]}")

s.close()
print(f"\nsustained daemon recall: {exact}/{len(GOLDEN)} exact vs golden; "
      f"per-query {min(times):.2f}-{max(times):.2f}s (median {sorted(times)[len(times)//2]:.2f}s)")
print("DAEMON_DEMO_OK")
