// rlm_gpu_recalld - persistent GPU blind-recall daemon for resonant_lattice.
//
// Loads the recall context + storage public key + master secret from <keysdir>, bridges the
// whole encrypted semantic_he corpus to the GPU ONCE at startup, then serves query requests
// over a Unix-domain socket: each request is a serialized query ciphertext; each reply is the
// ranked (id, score) list as JSON. Because the corpus stays resident, each query answers in
// about 7 s instead of the ~29 s one-shot cost (which re-bridges every time).
//
// Usage:  rlm_gpu_recalld <keysdir> <db> <socketpath> [topk]
// Wire protocol (little-endian; same-host):
//   request : uint32 topk, uint32 qlen, qlen bytes (serialized query ciphertext)
//   reply   : uint32 jlen, jlen bytes (JSON: {"n":N,"score_s":..,"top":[[id,score],...]})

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
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <csignal>
#include <cstring>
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

static std::string g_sockpath;
static void cleanup(int) { if (!g_sockpath.empty()) unlink(g_sockpath.c_str()); _exit(0); }

static bool read_n(int fd, void* buf, size_t n) {
    char* p = (char*)buf; size_t got = 0;
    while (got < n) { ssize_t r = read(fd, p + got, n - got); if (r <= 0) return false; got += (size_t)r; }
    return true;
}
static bool write_n(int fd, const void* buf, size_t n) {
    const char* p = (const char*)buf; size_t put = 0;
    while (put < n) { ssize_t r = write(fd, p + put, n - put); if (r <= 0) return false; put += (size_t)r; }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "usage: rlm_gpu_recalld <keysdir> <db> <socketpath> [topk]\n"; return 2; }
    const std::string K = std::string(argv[1]) + "/";
    const std::string DB = argv[2];
    g_sockpath = argv[3];
    const int default_topk = (argc > 4) ? std::atoi(argv[4]) : 0;
    const int batch = 1024;
    std::vector<int> devices{0};
    signal(SIGINT, cleanup); signal(SIGTERM, cleanup);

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

    auto rotsum = [&](FCKKS::Ciphertext& w) { for (int r = 1; r < batch; r <<= 1) { FCKKS::Ciphertext t(gcc); t.rotate(w, r); w.add(t); } };

    // bridge the corpus resident, once
    sqlite3* db = nullptr;
    if (sqlite3_open_v2(("file:" + DB + "?mode=ro").c_str(), &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_URI, nullptr) != SQLITE_OK) { std::cerr << "sqlite FAIL\n"; return 1; }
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
    std::cerr << "[recalld] bridged " << N << " cts resident in "
              << std::chrono::duration<double>(clk::now() - tb).count() << " s\n";

    // one-hot masks at the cosine-score level
    int lvl; { FCKKS::Ciphertext w(gcc); w.copy(corpus[0]); w.mult(corpus[0], true); rotsum(w); lvl = w.getLevel(); }
    std::vector<FCKKS::Plaintext> mask; mask.reserve(batch);
    for (int j = 0; j < batch; ++j) { std::vector<double> v(batch, 0.0); v[j] = 1.0;
        Plaintext p = cc->MakeCKKSPackedPlaintext(v, 1, lvl); FCKKS::RawPlainText rr = FCKKS::GetRawPlainText(cc, p); mask.emplace_back(gcc, rr); }

    // score one query ct (resident corpus + packing) -> ranked (id, score)
    auto score_query = [&](Ciphertext<DCRTPoly>& qct, int topk) -> std::vector<std::pair<double,int>> {
        FCKKS::RawCipherText rq = FCKKS::GetRawCipherText(cc, qct); FCKKS::Ciphertext gquery(gcc, rq);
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
        int Kk = (topk <= 0 || topk > N) ? N : topk;
        std::partial_sort(sc.begin(), sc.begin() + Kk, sc.end(), [](auto&a, auto&b){ return a.first > b.first; });
        sc.resize(Kk);
        return sc;
    };

    // listen
    unlink(g_sockpath.c_str());
    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un addr{}; addr.sun_family = AF_UNIX; std::strncpy(addr.sun_path, g_sockpath.c_str(), sizeof(addr.sun_path) - 1);
    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0) { std::cerr << "bind FAIL " << std::strerror(errno) << "\n"; return 1; }
    listen(srv, 8);
    std::cerr << "[recalld] READY on " << g_sockpath << " (N=" << N << ")\n";
    std::cout << "RECALLD_READY N=" << N << std::endl; // handshake line for the launcher

    while (true) {
        int cfd = accept(srv, nullptr, nullptr);
        if (cfd < 0) continue;
        uint32_t topk = 0, qlen = 0;
        if (!read_n(cfd, &topk, 4) || !read_n(cfd, &qlen, 4) || qlen == 0 || qlen > (64u << 20)) { close(cfd); continue; }
        std::string qb(qlen, '\0');
        if (!read_n(cfd, &qb[0], qlen)) { close(cfd); continue; }
        std::string json;
        try {
            Ciphertext<DCRTPoly> qct; std::stringstream ss(qb); Serial::Deserialize(qct, ss, SerType::BINARY);
            auto t0 = clk::now();
            auto sc = score_query(qct, topk ? (int)topk : default_topk);
            double dt = std::chrono::duration<double>(clk::now() - t0).count();
            std::ostringstream out; out.precision(8);
            out << "{\"n\":" << N << ",\"score_s\":" << dt << ",\"top\":[";
            for (size_t i = 0; i < sc.size(); ++i) out << (i ? "," : "") << "[" << sc[i].second << "," << sc[i].first << "]";
            out << "]}";
            json = out.str();
            std::cerr << "[recalld] served query in " << dt << " s\n";
        } catch (const std::exception& e) {
            json = std::string("{\"error\":\"") + e.what() + "\"}";
        }
        uint32_t jl = (uint32_t)json.size();
        write_n(cfd, &jl, 4); write_n(cfd, json.data(), jl);
        close(cfd);
    }
}
