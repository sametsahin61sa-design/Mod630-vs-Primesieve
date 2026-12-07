#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <iomanip>
#include <bit>
#include <omp.h>
#include <primesieve.hpp>

constexpr size_t L1_BYTES = 65536;
constexpr size_t L1_BITS  = L1_BYTES * 8;
constexpr uint64_t PRESIEVE_PERIOD = 11ULL * 13ULL * 17ULL * 19ULL * 23ULL;
constexpr uint64_t SMALL_LIMIT = 65536;

uint64_t modInv(uint64_t a, uint64_t m) {
    int64_t m0 = m, t, q, x0 = 0, x1 = 1;
    if (m == 1) return 0;
    while (a > 1) { q = a / m; t = m; m = a % m; a = t; t = x0; x0 = x1 - q * x0; x1 = t; }
    return static_cast<uint64_t>(x1 < 0 ? x1 + m0 : x1);
}

struct Node { uint32_t rel, p; int32_t next; };

uint64_t runMod630V6(uint64_t limit) {
    if (limit < 2) return 0;
    uint64_t base_cnt = 0;
    for (uint64_t sp : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL}) if (limit >= sp) base_cnt++;

    std::vector<uint64_t> rays;
    for (uint64_t r = 1; r < 630; ++r) if (std::gcd(r, 630ULL) == 1) rays.push_back(r);

    uint64_t slim = static_cast<uint64_t>(std::sqrt(limit)) + 1;
    std::vector<uint8_t> isp(slim + 1, 1);
    std::vector<uint64_t> sp, lp, inv_s, sq_s, inv_l, sq_l;
    for (uint64_t p = 2; p <= slim; ++p) {
        if (isp[p]) {
            if (p >= 29) {
                if (p <= SMALL_LIMIT) { sp.push_back(p); inv_s.push_back(modInv(630 % p, p)); sq_s.push_back(p * p); }
                else { lp.push_back(p); inv_l.push_back(modInv(630 % p, p)); sq_l.push_back(p * p); }
            }
            for (uint64_t i = p * p; i <= slim; i += p) isp[i] = 0;
        }
    }

    const uint64_t inv11 = modInv(630 % 11, 11), inv13 = modInv(630 % 13, 13);
    const uint64_t inv17 = modInv(630 % 17, 17), inv19 = modInv(630 % 19, 19), inv23 = modInv(630 % 23, 23);
    uint64_t total = 0;

    #pragma omp parallel reduction(+:total)
    {
        constexpr size_t TBITS = PRESIEVE_PERIOD + L1_BITS + 128;
        constexpr size_t TWORDS = (TBITS + 63) / 64;
        std::vector<uint64_t> tmpl(TWORDS), next_s(sp.size());
        alignas(64) uint64_t bits[L1_BYTES / 8];
        uint64_t max_segs = ((limit / 630) + L1_BITS + 2) / L1_BITS;
        std::vector<int32_t> head(max_segs, -1);
        std::vector<Node> pool(lp.size() + 16);

        #pragma omp for schedule(dynamic, 1)
        for (size_t r = 0; r < rays.size(); ++r) {
            uint64_t off = rays[r];
            if (off > limit) continue;
            uint64_t max_idx = ((limit - off) / 630) + 1;
            uint64_t nsegs = (max_idx + L1_BITS - 1) / L1_BITS;
            uint64_t lcnt = 0;

            std::memset(tmpl.data(), 0xFF, TWORDS * 8);
            auto mark = [&](uint64_t p, uint64_t inv) {
                uint64_t st = (((p - (off % p)) % p) * inv) % p;
                for (uint64_t idx = st; idx < TBITS; idx += p) tmpl[idx >> 6] &= ~(1ULL << (idx & 63));
            };
            mark(11, inv11); mark(13, inv13); mark(17, inv17); mark(19, inv19); mark(23, inv23);

            size_t act_s = 0;
            for (size_t j = 0; j < sp.size() && sq_s[j] <= limit; ++j) {
                uint64_t p = sp[j], sv = std::max(sq_s[j], off);
                uint64_t mi = (sv - off + 629) / 630;
                uint64_t fh = (((p - (off % p)) % p) * inv_s[j]) % p;
                if (fh < mi) fh += ((mi - fh + p - 1) / p) * p;
                next_s[act_s++] = fh;
            }

            std::fill(head.begin(), head.begin() + nsegs, -1);
            int32_t pptr = 0;
            for (size_t j = 0; j < lp.size() && sq_l[j] <= limit; ++j) {
                uint64_t p = lp[j], sv = std::max(sq_l[j], off);
                uint64_t mi = (sv - off + 629) / 630;
                uint64_t idx = (((p - (off % p)) % p) * inv_l[j]) % p;
                if (idx < mi) idx += ((mi - idx + p - 1) / p) * p;
                if (idx < max_idx) {
                    uint64_t sid = idx / L1_BITS;
                    pool[pptr] = {static_cast<uint32_t>(idx - sid * L1_BITS), static_cast<uint32_t>(p), head[sid]};
                    head[sid] = pptr++;
                }
            }

            for (uint64_t sid = 0; sid < nsegs; ++sid) {
                uint64_t s0 = sid * L1_BITS, s1 = std::min(s0 + L1_BITS, max_idx), slen = s1 - s0;
                size_t nw = (slen + 63) / 64;
                uint64_t pb = s0 % PRESIEVE_PERIOD;
                size_t sw = pb >> 6; uint32_t bs = pb & 63;

                if (bs == 0) std::memcpy(bits, &tmpl[sw], nw * 8);
                else {
                    uint32_t rs = 64 - bs;
                    for (size_t w = 0; w < nw; ++w) bits[w] = (tmpl[sw + w] >> bs) | (tmpl[sw + w + 1] << rs);
                }
                if (off == 1 && s0 == 0) bits[0] &= ~1ULL;
                if (slen % 64 != 0) bits[nw - 1] &= ((1ULL << (slen % 64)) - 1);

                for (size_t j = 0; j < act_s; ++j) {
                    uint64_t idx = next_s[j];
                    if (idx >= s1) continue;
                    uint64_t p = sp[j], p4 = p * 4;
                    while (idx + p4 <= s1) {
                        uint64_t r0 = idx - s0, r1 = r0 + p, r2 = r1 + p, r3 = r2 + p;
                        bits[r0 >> 6] &= ~(1ULL << (r0 & 63)); bits[r1 >> 6] &= ~(1ULL << (r1 & 63));
                        bits[r2 >> 6] &= ~(1ULL << (r2 & 63)); bits[r3 >> 6] &= ~(1ULL << (r3 & 63));
                        idx += p4;
                    }
                    while (idx < s1) { uint64_t rel = idx - s0; bits[rel >> 6] &= ~(1ULL << (rel & 63)); idx += p; }
                    next_s[j] = idx;
                }

                int32_t c = head[sid];
                while (c != -1) {
                    int32_t nxt = pool[c].next;
                    uint64_t rel = pool[c].rel, p = pool[c].p;
                    while (rel < slen) { bits[rel >> 6] &= ~(1ULL << (rel & 63)); rel += p; }
                    uint64_t na = s0 + rel;
                    if (na < max_idx) {
                        uint64_t ns = na / L1_BITS;
                        pool[c].rel = static_cast<uint32_t>(na - ns * L1_BITS);
                        pool[c].next = head[ns]; head[ns] = c;
                    }
                    c = nxt;
                }

                uint64_t sc = 0;
                #pragma omp simd reduction(+:sc)
                for (size_t w = 0; w < nw; ++w) sc += std::popcount(bits[w]);
                lcnt += sc;
            }
            total += lcnt;
        }
    }
    return base_cnt + total;
}

int main() {
    const uint64_t LIMIT = 10'000'000'000ULL;
    auto t1 = std::chrono::high_resolution_clock::now();
    uint64_t my_p = runMod630V6(LIMIT);
    auto t2 = std::chrono::high_resolution_clock::now();
    double my_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    auto t3 = std::chrono::high_resolution_clock::now();
    uint64_t ps_p = primesieve::count_primes(0, LIMIT);
    auto t4 = std::chrono::high_resolution_clock::now();
    double ps_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "[1] Mod-630 V6 FlatBucket : " << std::setw(9) << my_ms << " ms | Asal: " << my_p << "\n";
    std::cout << "[2] primesieve            : " << std::setw(9) << ps_ms << " ms | Asal: " << ps_p << "\n";
    std::cout << "[HIZ ORANI] primesieve / Mod-630 = " << (ps_ms / my_ms) << "x\n";
    return 0;
}
