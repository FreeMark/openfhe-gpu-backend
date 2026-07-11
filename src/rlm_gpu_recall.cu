// rlm_gpu_recall - production GPU blind-recall scorer for resonant_lattice.
//
// Reads the recall context + storage public key + master secret from <keysdir>
// (cc.bin/pk.bin/sk.bin, as exported by the Python side from the live keystore),
// bridges every stored ciphertext in <db>.semantic_he to the GPU once, then for each
// serialized query ciphertext computes the homomorphic cosine over the whole corpus
// (EvalMult + power-of-2 rotate-sum), packs the scores (one-hot mask + accumulate) so a
// handful of decrypts replace one-per-fact, and prints ranked (id, score) as JSON.
//
// Usage:  rlm_gpu_recall <keysdir> <db> <topk(0=all)> <query1.bin> [query2.bin ...]
// stdout: one JSON object; stderr: progress/diagnostics.
//
// The GPU (untrusted evaluator) receives only public material (ctx, public key, public
// eval/rotation keys) plus the encrypted corpus and query; the master secret is used only
// for the client-side decrypt of the (already homomorphically computed) scores.

#include <openfhe.h>
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"
#undef duration

#include "CKKS/Context.cuh"
#include "CKKS/Ciphertext.cuh"
#include "CKKS/Plaintext.cuh"
#include "CKKS/KeySwitchingKey.cuh"
#include "CKKS/openfhe-interface/RawCiphertext.cuh"

#include "sqlite3_shim.h"

#include <cuda_runtime.h>
#include <iostream>
#include <sstream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>

using namespace lbcrypto;
namespace FCKKS = FIDESlib::CKKS;
using clk = std::chrono::steady_clock;
static size_t gfreeMiB() { size_t f = 0, t = 0; cudaMemGetInfo(&f, &t); return f / (1024 * 1024); }

int main(int argc, char** argv) {
    if (argc < 5) { std::cerr << "usage: rlm_gpu_recall <keysdir> <db> <topk> <query.bin> [...]\n"; return 2; }
    const std::string K = std::string(argv[1]) + "/";
    const std::string DB = argv[2];
    const int topk = std::atoi(argv[3]);
    std::vector<std::string> qfiles(argv + 4, argv + argc);
    const int batch = 1024;
    std::vector<int> devices{0};

    CryptoContext<DCRTPoly> cc;
    if (!Serial::DeserializeFromFile(K + "cc.bin", cc, SerType::BINARY)) { std::cerr << "cc FAIL\n"; return 1; }
    cc->Enable(PKE); cc->Enable(KEYSWITCH); cc->Enable(LEVELEDSHE); cc->Enable(ADVANCEDSHE); cc->Enable(PRE);
    PublicKey<DCRTPoly> pk; PrivateKey<DCRTPoly> sk;
    Serial::DeserializeFromFile(K + "pk.bin", pk, SerType::BINARY);
    Serial::DeserializeFromFile(K + "sk.bin", sk, SerType::BINARY);

    cc->EvalMultKeyGen(sk);
    std::vector<int> rotIdx; for (int r = 1; r < batch; r <<= 1) rotIdx.push_back(r);
    FCKKS::GenRotationKeys(sk, rotIdx);
    FCKKS::RawParams rp = FCKKS::GetRawParams(cc);
    FCKKS::Parameters fp{}; fp.batch = 100;
    FCKKS::Context gcc = FCKKS::GenCryptoContextGPU(fp.adaptTo(rp), devices);
    { FCKKS::KeySwitchingKey ksk(gcc); FCKKS::RawKeySwitchKey raw = FCKKS::GetEvalKeySwitchKey(pk); ksk.Initialize(raw); gcc->AddEvalKey(std::move(ksk)); }
    FCKKS::AddRotationKeys(pk, gcc, rotIdx);
    std::cerr << "[rlm_gpu_recall] keys ready\n";

    auto rotsum = [&](FCKKS::Ciphertext& w) { for (int r = 1; r < batch; r <<= 1) { FCKKS::Ciphertext t(gcc); t.rotate(w, r); w.add(t); } };

    // bridge the corpus resident
    sqlite3* db = nullptr;
    if (sqlite3_open_v2(("file:" + DB + "?mode=ro").c_str(), &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_URI, nullptr) != SQLITE_OK) {
        std::cerr << "sqlite open FAIL\n"; return 1; }
    sqlite3_stmt* st = nullptr;
    sqlite3_prepare_v2(db, "SELECT id, ct FROM semantic_he ORDER BY id", -1, &st, nullptr);
    std::vector<int> ids; std::vector<FCKKS::Ciphertext> corpus;
    auto tb = clk::now();
    while (sqlite3_step(st) == SQLITE_ROW) {
        int id = sqlite3_column_int(st, 0);
        std::string data((const char*)sqlite3_column_blob(st, 1), (size_t)sqlite3_column_bytes(st, 1));
        Ciphertext<DCRTPoly> sct; std::stringstream ss(data); Serial::Deserialize(sct, ss, SerType::BINARY);
        FCKKS::RawCipherText r = FCKKS::GetRawCipherText(cc, sct);
        corpus.emplace_back(gcc, r); ids.push_back(id);
        if (gfreeMiB() < 1500) { std::cerr << "VRAM guard at " << ids.size() << "\n"; break; }
    }
    sqlite3_finalize(st); sqlite3_close(db);
    const int N = (int)ids.size();
    const int GRP = (N + batch - 1) / batch;
    double bridge_s = std::chrono::duration<double>(clk::now() - tb).count();
    std::cerr << "[rlm_gpu_recall] bridged " << N << " cts resident in " << bridge_s << " s\n";

    // one-hot masks at the cosine-score level
    int lvl; { FCKKS::Ciphertext w(gcc); w.copy(corpus[0]); w.mult(corpus[0], true); rotsum(w); lvl = w.getLevel(); }
    std::vector<FCKKS::Plaintext> mask; mask.reserve(batch);
    for (int j = 0; j < batch; ++j) { std::vector<double> v(batch, 0.0); v[j] = 1.0;
        Plaintext p = cc->MakeCKKSPackedPlaintext(v, 1, lvl); FCKKS::RawPlainText rr = FCKKS::GetRawPlainText(cc, p); mask.emplace_back(gcc, rr); }

    std::ostringstream out;
    out.precision(8);
    out << "{\"n\":" << N << ",\"bridge_s\":" << bridge_s << ",\"queries\":[";
    for (size_t qi = 0; qi < qfiles.size(); ++qi) {
        Ciphertext<DCRTPoly> qct;
        if (!Serial::DeserializeFromFile(qfiles[qi], qct, SerType::BINARY)) { std::cerr << "query load FAIL: " << qfiles[qi] << "\n"; return 1; }
        FCKKS::RawCipherText rq = FCKKS::GetRawCipherText(cc, qct); FCKKS::Ciphertext gquery(gcc, rq);
        auto tq = clk::now();
        std::vector<FCKKS::Ciphertext> acc; acc.reserve(GRP); for (int g = 0; g < GRP; ++g) acc.emplace_back(gcc);
        std::vector<char> init(GRP, 0);
        for (int i = 0; i < N; ++i) {
            FCKKS::Ciphertext w(gcc); w.copy(corpus[i]); w.mult(gquery, true); rotsum(w);
            int g = i / batch, slot = i % batch;
            w.multPt(mask[slot], false);
            if (!init[g]) { acc[g].copy(w); init[g] = 1; } else acc[g].add(w);
        }
        std::vector<std::pair<double,int>> sc; sc.reserve(N);
        for (int g = 0; g < GRP; ++g) {
            int gs = std::min(batch, N - g * batch);
            FCKKS::RawCipherText rr; acc[g].store(rr); auto o = qct->Clone(); FCKKS::GetOpenFHECipherText(o, rr);
            Plaintext pt; cc->Decrypt(sk, o, &pt); pt->SetLength(gs); auto vals = pt->GetRealPackedValue();
            for (int j = 0; j < gs; ++j) sc.emplace_back(vals[j], ids[g * batch + j]);
        }
        int K = (topk <= 0 || topk > N) ? N : topk;
        std::partial_sort(sc.begin(), sc.begin() + K, sc.end(), [](auto&a, auto&b){ return a.first > b.first; });
        double score_s = std::chrono::duration<double>(clk::now() - tq).count();
        std::cerr << "[rlm_gpu_recall] scored query " << qi << " in " << score_s << " s\n";
        out << (qi ? "," : "") << "{\"score_s\":" << score_s << ",\"top\":[";
        for (int i = 0; i < K; ++i) out << (i ? "," : "") << "[" << sc[i].second << "," << sc[i].first << "]";
        out << "]}";
    }
    out << "]}";
    std::cout << out.str() << std::endl;
    return 0;
}
