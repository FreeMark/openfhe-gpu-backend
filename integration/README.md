# resonant_lattice integration (P6)

GPU-accelerated blind recall, wired into `resonant_lattice` behind a pure-accelerator seam
with CPU fallback.

## Pieces

- **`../src/rlm_gpu_recall.cu`** - the native scorer. Reads `cc.bin`/`pk.bin`/`sk.bin` from a
  keys dir, bridges every `semantic_he` ciphertext to the GPU once, scores each query
  ciphertext (homomorphic cosine + power-of-2 rotate-sum), packs the scores (one-hot mask +
  accumulate) so a handful of decrypts replace one-per-fact, and prints ranked `(id, score)`
  as JSON. Build with the same recipe as the gate harnesses (CUDA 13.2, FIDESlib, device LTO).
- **`gpu_recall.py`** - `GPUBlindBackend`: `.available()` (openfhe importable, binary + DB
  present, CUDA GPU present, master secret loaded) and `.scores(query_vec) -> [(id, score), ...]`.
  It encrypts the query with the SAME `BlindRecallPRE` context the store holds, invokes the
  native scorer, and parses the JSON. Any failure raises so the caller falls back to CPU.
- **`gpu_integration_demo.py`** - end-to-end proof on the node: query text -> embed -> GPU recall
  -> the real `BlindRetriever._materialize_blind`; 3/3 exact vs the plaintext golden, plus the
  fallback path (missing binary -> `available()` False -> CPU `blind_scores`).

## The seam (already applied to the canonical `retrieval.py`, off by default)

`BlindRetriever.__init__` gained an optional `gpu_backend=None`; `blind_scores` tries it first:

```python
def blind_scores(self, query_vec):
    if self._gpu_backend is not None:
        try:
            if self._gpu_backend.available():
                return self._gpu_backend.scores(query_vec)
        except Exception as e:
            logger.warning("GPU blind backend failed (%s); falling back to CPU scan", e)
    # ... existing CPU streaming scan unchanged ...
```

With `gpu_backend=None` (the default) behavior is byte-identical to the CPU-only path, so the
change is non-breaking everywhere, including hosts without CUDA or openfhe.

## Activating it (config-driven)

Three config keys (all default-inert, so nothing changes until you set them):

- `blind_gpu_recall` (bool, default `false`) - turn the accelerator on.
- `blind_gpu_socket` - Unix socket of a resident daemon (`rlm_gpu_recalld`); preferred, ~7 s/query.
- `blind_gpu_binary` - path to the one-shot scorer (`rlm_gpu_recall`); fallback, ~29 s/query.

`BlindTier.decorate_retriever` reads these, constructs a `GPUBlindBackend`, and attaches it only
if `available()` - otherwise the retriever keeps the CPU scan, so enabling it is always safe.

For sustained ~7 s/query, run the daemon so the corpus stays resident:

```
rlm_gpu_recalld <keysdir> <db> /run/rlm_recall.sock 0
```

`<keysdir>` holds `cc.bin`/`pk.bin`/`sk.bin` (exported by the Python side from the live keystore);
the daemon bridges the corpus once (~22 s) then answers each query in ~7 s. Point
`blind_gpu_socket` at that socket. (A systemd `--user` unit is the natural way to keep it warm.)

## Performance (real vault, RTX 3090 Ti, 4,952 facts)

| path | per query |
|---|---|
| CPU streaming scan | ~356 s |
| GPU, naive per-fact stream (P4) | ~81 s |
| GPU, corpus resident + batched decrypt (P5) | ~7 s (after a ~22 s one-time corpus bridge) |

Each `GPUBlindBackend.scores()` call currently re-bridges the corpus (a fresh process), so a
one-shot recall is ~29 s; a persistent scorer daemon holding the corpus resident answers each
query in ~7 s. Parity is exact (5/5 queries match the plaintext top-10; per-id scores ~1e-11).

## Trust boundary

The GPU (untrusted evaluator) receives only public material - context, storage public key,
public eval/rotation keys - plus the encrypted corpus and encrypted query. The master secret is
used only to decrypt the already-homomorphically-computed scalar scores on the trusted host. The
GPU never sees a secret and never decrypts.
