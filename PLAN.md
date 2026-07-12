# OpenFHE GPU Backend - Plan

> Working title: **openfhe-gpu-backend** (codename candidates: "Lattice Forge",
> "cuLattice"; final name TBD). MIT licensed, open source. Born 2026-07-11 out of
> the blind-recall bench, which proved the CPU scan is memory-bandwidth-bound and
> that the GPU is the obvious next rung.
>
> **STATUS 2026-07-11: end to end. The real encrypted vault scores on the GPU with exact
> top-k parity, in single-digit seconds per query, wired into resonant_lattice with CPU
> fallback (P0 through P6 done).** The direction is to **integrate FIDESlib**, an existing
> MIT-licensed, OpenFHE-interoperable GPU CKKS library, rather than write low-level CUDA
> kernels from scratch. The homomorphic scan is bit-exact on the GPU, the existing encrypted
> vault loads without re-encryption, and the secret key never touches the GPU. On the real
> roughly 4,952-fact vault: 5 of 5 queries match the plaintext top-10 exactly, at about 7 s
> per query with the corpus resident (a ~50x speedup over the 356 s CPU baseline), packaged
> behind a pure-accelerator seam with CPU fallback. See Section 3 (measured results), Section
> 7 (phases, all done), and integration/ (the resonant_lattice wiring). What remains is
> hardening and release (P7): config-driven activation, a resident scorer daemon, larger-than-
> VRAM tiling, cross-version validation, and the MIT release.

## 1. One-line vision

An open (MIT) GPU acceleration path for OpenFHE CKKS that keeps ciphertext semantics
and security level bit-identical to the CPU library while moving the inner-product
hot path onto the GPU. First concrete target: make blind vector recall (homomorphic
cosine over an encrypted corpus) interactive instead of minutes per query.

## 2. The pivot: FIDESlib

When this plan was first drafted it assumed we would write CUDA NTT and key-switching
kernels from scratch (the original phases P1 to P4). During the spike we found
**FIDESlib** (github.com/CAPS-UMU/FIDESlib, University of Murcia, arXiv 2507.04775):
an MIT-licensed, actively maintained, server-side CKKS GPU library that is fully
interoperable with OpenFHE 1.5.1 (our exact version), targets CUDA 12 and 13 and
Ampere-and-newer GPUs, and already ships optimized GPU kernels for every CKKS
primitive including bootstrapping.

This changes the project from "write the kernels" to "integrate a proven MIT kernel
library and build the batched, corpus-resident blind-recall path on top of it." The
original north-star rationale (an MIT open GPU CKKS capability that stays community
property rather than a licensed lock-in) is largely met by FIDESlib itself. Our novel
contribution is therefore the application integration: the batched cosine over a
VRAM-resident corpus, a batched-decrypt path, and a clean CPU-fallback seam, not the
low-level arithmetic.

## 3. Measured results (dev node, RTX 3090 Ti, CUDA 13.2)

At our recall parameters (multiplicative depth 1, scaling modulus 50 bits, batch 1024,
ring 16384, 128-bit security), with the inner product composed as one ciphertext
multiply plus a ten-step rotate-and-sum reduction:

**Gate 1, self-contained GPU parity and timing.**
- Bit-exact parity: maximum absolute error versus the plaintext cosine is about 8e-12
  at the full 4,952-fact scale. Parity is the gate, and it passed.
- GPU scoring of 4,952 facts: 6.5 s, versus about 356 s on CPU. Roughly 54x on the
  offloaded hot path.
- End to end including a naive per-fact decrypt: 34 s, roughly 10x. The per-fact CPU
  decrypt (about 28 s) is now the dominant cost and is the target of the
  batched-decrypt work in Section 6.
- VRAM: the whole encrypted corpus is resident in about 8 GB, well inside the 24 GB
  card. Per-fact footprint is about 1.5 MB, so a single 3090 Ti holds roughly 15,000
  facts fully resident before corpus tiling is needed. Memory is bounded when the scan
  streams scores (score, decrypt, free) rather than holding them all.

**Gate 2, serialization interop.** A program linking only the FIDESlib-patched OpenFHE
C++ read a context, evaluation keys, ciphertexts, and secret key that were serialized
by the unpatched OpenFHE Python wheel, recomputed the inner product, and decrypted the
wheel's own result ciphertext, all matching to about 1e-11. The FIDESlib patch is
access-exposure only and does not change the serialization format, so the existing
encrypted vault loads without re-encryption.

**Gate 3, GPU bridge on a real serialized ciphertext (the P3 milestone).** A single
harness deserialized the wheel-written context, public key, secret key, and two input
ciphertexts, regenerated the public relin and rotation key-switch keys from the secret
(the production model: the trusted client mints public evaluation keys and hands them to
the untrusted GPU), built the GPU context straight from the OpenFHE context via
GetRawParams and adaptTo, bridged the two ciphertexts to the GPU with GetRawCipherText,
computed the homomorphic inner product on the GPU (one ciphertext multiply plus a
power-of-2 rotate-and-sum over the batch), bridged the score back with
GetOpenFHECipherText, and decrypted it on the CPU. The result matched the CPU golden to
about 1.8e-12. The secret key never touched the GPU; only the context, public key, public
evaluation keys, and ciphertexts crossed the boundary. This confirms the low-level
FIDESlib::CKKS layer scores foreign (externally serialized) ciphertexts, which is the
mechanism the real vault will use.

## 4. Guiding invariants (non-negotiable)

1. **Bit-exact ring arithmetic** versus OpenFHE CPU on identical inputs. The GPU
   changes speed only, never the ciphertext, never the security level. (CKKS
   encode and decode are approximate by design; that tolerance is separate and
   unchanged.) Verified at Gate 1 (about 8e-12).
2. **CPU fallback always present.** The GPU is an accelerator, never a hard dependency.
3. **Correctness-first.** A golden-vector parity gate blocks every path before any
   performance claim.
4. **MIT throughout, no copyleft contamination.** FIDESlib is MIT and OpenFHE is
   BSD-2-Clause, so the stack is license-clean. Study GPL-licensed libraries
   (for example Phantom-FHE) for ideas only; do not copy their code.
5. **Portable design.** CUDA (NVIDIA) first; keep a clean seam for HIP/ROCm later.
   FIDESlib is CUDA today, which fits.

## 5. Trust boundary on the GPU (unchanged from the blind store)

The GPU store receives exactly the material the CPU store already receives: the crypto
context, the public key, and the evaluation keys (multiply plus rotation). Evaluation
keys are public by design. They are RLWE encryptions of the secret under itself and
exist precisely so an untrusted evaluator can rotate and multiply ciphertext without
ever decrypting. The secret key and the user passphrase never go to the GPU. Rotation
keys, when they need generating, are produced once in the trusted user or client
context and handed to the GPU as public evaluation keys. The GPU is simply a faster
untrusted evaluator, and the blind property (the store computes on ciphertext it can
never read) is preserved unchanged.

## 6. Architecture and integration path

FIDESlib exposes two layers:

- A high-level API that mirrors OpenFHE (same CCParams, EvalMult, EvalRotate, Decrypt),
  with the ciphertext moved to the GPU by a LoadContext call. This is what Gate 1 used.
  It cannot import a foreign (externally serialized) ciphertext.
- A low-level `FIDESlib::CKKS` layer that works directly on native OpenFHE objects:
  `GetRawCipherText` moves an OpenFHE ciphertext to the GPU, `GetOpenFHECipherText`
  moves it back, `GetRawParams` builds the GPU context from an OpenFHE context, and
  `GenRotationKeys` mints rotation keys on demand. This is the path for scoring the
  existing encrypted vault, since those ciphertexts are deserialized with the patched
  OpenFHE C++ and then bridged to the GPU.

Integration sequence:
- **A. Prove the GPU bridge** on generated ciphertexts (Gate 2 continuation): OpenFHE
  deserialize, bridge to GPU, score, bridge back, decrypt, assert equality with the CPU
  result. **DONE (Gate 3):** matched the CPU golden to about 1.8e-12; the secret key never
  reached the GPU. Harness lives at spike/gate3_bridge (an external CMake project linking
  fideslib::fideslib plus the static OpenFHE it carries).
- **B. Score the real vault** on the GPU and validate the top-k against the known-good
  parity report. **DONE (Gate 4):** the roughly 4,952-fact encrypted vault (the depth-2
  BlindRecallPRE context) scored on the GPU with 5 of 5 queries matching the plaintext
  top-10 exactly and in order, per-id scores identical to the CPU reference. The depth-2
  PRE context loads and scores on the GPU unchanged. Harness lives at spike/gate4_vault
  (streams the encrypted rows from the vault database and scores each against a resident
  query ciphertext).
- **C. Batched decrypt** to remove the per-fact decrypt bottleneck by packing many
  scores into a few ciphertexts.
- **D. Wire into resonant_lattice** behind a flag with CPU fallback, reusing the
  existing streaming recall seam (the query is prepared once, ciphertexts are paged in),
  which already matches the GPU residency pattern.

## 7. Phases (updated)

- **P0 Foundations. DONE.** Scope locked (CKKS, inner-product path first). Build proven
  on the dev node: patched OpenFHE 1.5.1 plus FIDESlib for the target GPU architecture,
  under CUDA 13.2. Correctness harness written. Golden values exported from OpenFHE CPU.
- **P1 Parity and speedup on the GPU. DONE (Gate 1).** Bit-exact inner product, about
  54x on the hot path, VRAM envelope characterized.
- **P2 Serialization interop. DONE (Gate 2).** The patched C++ reads wheel-serialized
  context, keys, and ciphertexts bit-exactly.
- **P3 GPU bridge on real ciphertexts. DONE (Gate 3).** The low-level `FIDESlib::CKKS`
  bridge scored a wheel-serialized ciphertext on the GPU and matched the CPU value to
  about 1.8e-12, with the secret key never leaving the trusted client.
- **P4 Real-vault validation. DONE (Gate 4).** Scored the roughly 4,952-fact encrypted
  vault on the GPU (depth-2 BlindRecallPRE) with 5 of 5 queries exactly matching the
  plaintext top-10, per-id scores identical to the CPU reference. Public evaluation keys
  were regenerated from the master secret unwrapped from the real keystore.
- **P5 Batched decrypt and residency. DONE (Gate 5).** Two optimizations took the real
  vault to interactive: (1) residency, bridge all 4,952 stored ciphertexts to the GPU once
  (22 s one-time, about 10.7 GB resident), reused across queries; (2) batched decrypt, mask
  each cosine score into its own slot and accumulate, packing up to 1,024 scores per
  ciphertext so five decrypts replace 4,952. Result: about 7.06 s per query (1.43 ms/fact)
  with 5 of 5 queries still exactly matching the plaintext top-10. That is roughly 50x the
  356 s CPU baseline and 11x the naive Gate 4 streaming. Harness at spike/gate5_fast. Still
  open for very large corpora: a residency manager with corpus tiling beyond about 15,000
  facts on one 24 GB card. Implementation trap recorded: addMultPt's NoiseLevel contract
  (acc at 2, score and mask at 1) with asserts compiled out in Release; the robust pattern
  is an in-place multPt by the mask (which handles the NoiseLevel-2 cosine score) then a
  plain add.
- **P6 Integration. DONE.** Wired into resonant_lattice as a pure accelerator with CPU
  fallback. A reusable native scorer (src/rlm_gpu_recall.cu) emits ranked (id, score) JSON;
  a Python adapter (integration/gpu_recall.py, GPUBlindBackend) encrypts the query with the
  same BlindRecallPRE context, invokes the scorer, and returns the same shape as the CPU
  path, raising on any failure so the caller falls back. The seam is a surgical, off-by-default
  addition to BlindRetriever (an optional gpu_backend; blind_scores tries it, else the existing
  CPU scan), byte-identical when no backend is passed. Proven end to end on the node against the
  real vault: query text to embed to GPU recall to the real materialization, 3 of 3 exact vs the
  plaintext golden, and the fallback path exercised. Remaining for a live deployment: construct
  the backend in the blind tier from two config keys (blind_gpu_recall, blind_gpu_binary), and
  optionally run the scorer as a resident daemon so each query is about 7 s instead of the
  one-shot about 29 s.
- **P7 Hardening and release. IN PROGRESS.** Done: a resident scorer daemon
  (src/rlm_gpu_recalld.cu) that holds the corpus on the GPU and serves queries over a Unix
  socket, sustaining about 7 s per query (proven: 5 of 5 exact through the real retriever
  materialization); and config-driven activation (three default-inert keys blind_gpu_recall /
  blind_gpu_socket / blind_gpu_binary wired through BlindTier, off by default). The project is
  now a git repo with a README and MIT license. Remaining: larger-than-VRAM corpus tiling and
  multi-GPU (beyond ~15,000 facts on one 24 GB card); precision and security validation across
  OpenFHE point releases; the config page regeneration on deploy; and the public MIT release
  plus an upstream contribution offer to the FIDESlib and OpenFHE communities.

## 8. Success metric

- Bit-exact parity on every primitive. This is the gate, not a stretch goal. Achieved at
  Gate 1 (about 8e-12) and confirmed across the serialization boundary at Gate 2
  (about 1e-11).
- The 4,952-fact blind recall: about 356 s on CPU today. GPU scoring already lands at
  6.5 s. End to end is 34 s with a naive decrypt, and the batched-decrypt work targets
  single-digit seconds, with sub-second plausible via a GPU argmax or top-k path that
  avoids decrypting every score.
- A clean, buildable MIT repository others can extend, integrating FIDESlib with a CPU
  fallback.

## 9. Hardware and dev context

- **Dev GPU:** RTX 3090 Ti (Ampere, sm_86, 24 GB). The roughly 8 GB resident working set
  fits with large headroom.
- **Dev host:** a Linux node that also runs the resonant_lattice agents. The GPU is
  otherwise idle (the language models run on CPU), so GPU runtime work does not contend
  with the agents; builds are capped and de-prioritized so they do not either.
- **Toolchain:** gcc and g++ 13, CMake 3.28, CUDA 13.2, OpenFHE 1.5.1 (patched by
  FIDESlib), FIDESlib built for the single target GPU architecture.
- **Reference workload:** the roughly 4,952-fact encrypted corpus from the
  resonant_lattice blind-store experiment, a ready bit-exact benchmark and integration
  test.

## 10. Open questions (retire early)

- Confirm the depth-2 PRE recall context (as used by the deployed vault) loads and scores
  on the GPU; the PRE feature is only used for re-encryption, not for scoring, so it is
  expected to load, but confirm it.
- Confirm the stored EvalSum automorphism keys already cover the rotation indices the
  GPU inner product needs, so no key regeneration is required for scoring.
- Batched-decrypt packing scheme and its interaction with the streaming scan.
- Precision and security validation across OpenFHE point releases.
- Larger-than-VRAM corpus tiling and multi-GPU, for corpora beyond roughly 15,000 facts
  on a single 24 GB card.

## 11. Relationship to resonant_lattice

This backend is a general-purpose contribution, but its first customer and proving ground
is the resonant_lattice blind store. The streaming CPU scan (the v1.4.1 bounded-RAM
recall path) is the CPU-side answer to the same bottleneck this project attacks on the
GPU, and the two are complementary: the CPU path bounds memory, the GPU path attacks
latency. With the GPU path proven, blind recall moves from minutes toward seconds, and a
live blind quiz over the encrypted vault becomes reachable. Neither path blocks the other.
