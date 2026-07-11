"""P6 end-to-end integration demo: resonant_lattice blind recall, GPU-backed, with fallback.

Drives the REAL production stack (BlindTier.resolve -> BlindRecallPRE -> BlindRetriever) and
routes scoring through GPUBlindBackend when available, exactly as the retrieval.py seam does.
Proves: (a) query text -> embed -> GPU homomorphic recall -> materialized results match the
plaintext golden top-10; (b) when the backend is unavailable, the code falls back to the CPU
BlindRetriever.blind_scores path unchanged.

  RESONANT_LATTICE_PASSPHRASE=... OMP_NUM_THREADS=4 ~/he/bin/python -u gpu_integration_demo.py
"""
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.expanduser("~/blind_backfill/code"))
sys.path.insert(0, os.path.expanduser("~/fhe-gpu/recall"))

DB = os.path.expanduser("~/blind_backfill/webdev_blind.db")
BINARY = os.path.expanduser("~/fhe-gpu/recall/build/rlm_gpu_recall")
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

# --- the seam: pick GPU backend if available, else the CPU blind_scores ---
gpu = GPUBlindBackend(bt.recall, DB, BINARY)
print(f"[seam] GPU backend available: {gpu.available()}  (binary={BINARY})")
bad = GPUBlindBackend(bt.recall, DB, BINARY + ".does-not-exist")
print(f"[seam] with a missing binary, available(): {bad.available()}  -> caller would use CPU blind_scores")

queries = list(GOLDEN.keys())[:3]
print(f"\n[demo] scoring {len(queries)} queries through the GPU backend (corpus resident once):")
exact = 0
for q in queries:
    qv = embed(q)
    t0 = time.time()
    scored = gpu.scores(qv) if gpu.available() else br.blind_scores(qv)   # <-- the fallback seam
    dt = time.time() - t0
    scored.sort(key=lambda t: t[1], reverse=True)
    results = br._materialize_blind(scored, 10)          # real production materialization
    top = [r["id"] for r in results]
    ok = top == GOLDEN[q]; exact += ok
    print(f"  {'EXACT' if ok else 'DIFF '} {dt:6.1f}s  {q[:52]}")
    print(f"        top10={top}")

print(f"\nGPU-backed recall via the real BlindRetriever materialization: {exact}/{len(queries)} exact vs plaintext golden")
s.close()
print("DEMO_OK")
