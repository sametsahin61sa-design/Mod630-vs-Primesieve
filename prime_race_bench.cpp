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

// L1/L2 Önbellek Segmenti: 64 KB (524.288 bit)
constexpr size_t L1_BYTES = 65536;
constexpr size_t L1_BITS  = L1_BYTES * 8;

// Pre-Sieve: 11 * 13 * 17 * 19 * 23 = 1.062.347 bit (~132 KB L2 Cache tam uyum)
constexpr uint64_t PRESIEVE_PERIOD = 11ULL * 13ULL * 17ULL * 19ULL * 23ULL;

// Küçük / Büyük Asal Sınırı
constexpr uint64_t SMALL_PRIME_LIMIT = 65536;

uint64_t modInverse(uint64_t a, uint64_t m) {
    int64_t m0 = m, t, q;
    int64_t x0 = 0, x1 = 1;
    if (m == 1) return 0;
    while (a > 1) {
        q = a / m;
        t = m; m = a % m; a = t;
        t = x0; x0 = x1 - q * x0; x1 = t;
    }
    if (x1 < 0) x1 += m0;
    return static_cast<uint64_t>(x1);
}

std::vector<uint64_t> generateMod630Rays() {
    std::vector<uint64_t> rays;
    rays.reserve(144);
    for (uint64_t r = 1; r < 630; ++r) {
        if (std::gcd(r, 630ULL) == 1) rays.push_back(r);
    }
    return rays;
}

std::vector<uint64_t> getBasePrimes(uint64_t limit) {
    std::vector<uint8_t> is_prime(limit + 1, 1);
    std::vector<uint64_t> primes;
    for (uint64_t p = 2; p <= limit; ++p) {
        if (is_prime[p]) {
            if (p >= 29) primes.push_back(p);
            for (uint64_t i = p * p; i <= limit; i += p) is_prime[i] = 0;
        }
    }
    return primes;
}

// Sıfır bellek tahsisli (Linked-List in Flat Array) Bucket düğümü
struct FlatBucketNode {
    uint32_t rel_idx;
    uint32_t prime;
    int32_t  next;
};

uint64_t runMod630RecordSieveV6(uint64_t limit) {
    if (limit < 2) return 0;

    uint64_t base_count = 0;
    const uint64_t small_bases[] = {2, 3, 5, 7, 11, 13, 17, 19, 23};
    for (uint64_t sp : small_bases) {
        if (limit >= sp) base_count++;
    }

    const std::vector<uint64_t> rays = generateMod630Rays();
    uint64_t sqrt_lim = static_cast<uint64_t>(std::sqrt(limit)) + 1;
    std::vector<uint64_t> all_primes = getBasePrimes(sqrt_lim);

    std::vector<uint64_t> small_primes, large_primes;
    for (uint64_t p : all_primes) {
        if (p <= SMALL_PRIME_LIMIT) small_primes.push_back(p);
        else large_primes.push_back(p);
    }

    std::vector<uint64_t> inv_small(small_primes.size());
    std::vector<uint64_t> sq_small(small_primes.size());
    for (size_t j = 0; j < small_primes.size(); ++j) {
        inv_small[j] = modInverse(630 % small_primes[j], small_primes[j]);
        sq_small[j]  = small_primes[j] * small_primes[j];
    }

    std::vector<uint64_t> inv_large(large_primes.size());
    std::vector<uint64_t> sq_large(large_primes.size());
    for (size_t j = 0; j < large_primes.size(); ++j) {
        inv_large[j] = modInverse(630 % large_primes[j], large_primes[j]);
        sq_large[j]  = large_primes[j] * large_primes[j];
    }

    const uint64_t inv11 = modInverse(630 % 11, 11);
    const uint64_t inv13 = modInverse(630 % 13, 13);
    const uint64_t inv17 = modInverse(630 % 17, 17);
    const uint64_t inv19 = modInverse(630 % 19, 19);
    const uint64_t inv23 = modInverse(630 % 23, 23);

    uint64_t ray_primes_found = 0;

    #pragma omp parallel reduction(+:ray_primes_found)
    {
        constexpr size_t TEMPLATE_BITS = PRESIEVE_PERIOD + L1_BITS + 128;
        constexpr size_t TEMPLATE_WORDS = (TEMPLATE_BITS + 63) / 64;
        std::vector<uint64_t> tmpl(TEMPLATE_WORDS);
        std::vector<uint64_t> next_small(small_primes.size());
        alignas(64) uint64_t bitset[L1_BYTES / 8];

        // Thread başına tek seferlik Flat Bucket bellek havuzu (Zero-Allocation!)
        uint64_t max_possible_idx = (limit / 630) + 2;
        uint64_t max_segments = (max_possible_idx + L1_BITS - 1) / L1_BITS;
        std::vector<int32_t> bucket_head(max_segments, -1);
        std::vector<FlatBucketNode> bucket_pool(large_primes.size() + 16);

        #pragma omp for schedule(dynamic, 1)
        for (size_t r = 0; r < rays.size(); ++r) {
            uint64_t offset = rays[r];
            if (offset > limit) continue;

            uint64_t max_idx = ((limit - offset) / 630) + 1;
            uint64_t num_segments = (max_idx + L1_BITS - 1) / L1_BITS;
            uint64_t local_count = 0;

            std::memset(tmpl.data(), 0xFF, TEMPLATE_WORDS * sizeof(uint64_t));
            auto mark_presieve = [&](uint64_t p, uint64_t inv) {
                uint64_t start = (((p - (offset % p)) % p) * inv) % p;
                for (uint64_t idx = start; idx < TEMPLATE_BITS; idx += p) {
                    tmpl[idx >> 6] &= ~(1ULL << (idx & 63));
                }
            };
            mark_presieve(11, inv11);
            mark_presieve(13, inv13);
            mark_presieve(17, inv17);
            mark_presieve(19, inv19);
            mark_presieve(23, inv23);

            // Küçük asalların p^2 başlangıç indeksleri
            size_t active_small = 0;
            for (size_t j = 0; j < small_primes.size(); ++j) {
                uint64_t p = small_primes[j];
                uint64_t sq = sq_small[j];
                if (sq > limit) break;
                uint64_t start_val = (sq > offset) ? sq : offset;
                uint64_t min_idx = (start_val - offset + 629) / 630;
                uint64_t first_hit = (((p - (offset % p)) % p) * inv_small[j]) % p;
                if (first_hit < min_idx) {
                    first_hit += ((min_idx - first_hit + p - 1) / p) * p;
                }
                next_small[active_small++] = first_hit;
            }

            // Büyük asalları Flat Bucket havuzuna yerleştir (Heap tahsisi yok!)
            std::fill(bucket_head.begin(), bucket_head.begin() + num_segments, -1);
            int32_t pool_ptr = 0;
            for (size_t j = 0; j < large_primes.size(); ++j) {
                uint64_t p = large_primes[j];
                uint64_t sq = sq_large[j];
                if (sq > limit) break;
                uint64_t start_val = (sq > offset) ? sq : offset;
                uint64_t min_idx = (start_val - offset + 629) / 630;
                uint64_t idx = (((p - (offset % p)) % p) * inv_large[j]) % p;
                if (idx < min_idx) {
                    idx += ((min_idx - idx + p - 1) / p) * p;
                }
                if (idx < max_idx) {
                    uint64_t seg_id = idx / L1_BITS;
                    int32_t node_id = pool_ptr++;
                    bucket_pool[node_id] = {
                        static_cast<uint32_t>(idx - seg_id * L1_BITS),
                        static_cast<uint32_t>(p),
                        bucket_head[seg_id]
                    };
                    bucket_head[seg_id] = node_id;
                }
            }

            for (uint64_t seg_id = 0; seg_id < num_segments; ++seg_id) {
                uint64_t seg_start = seg_id * L1_BITS;
                uint64_t seg_end = std::min(seg_start + L1_BITS, max_idx);
                uint64_t seg_len = seg_end - seg_start;
                size_t num_words = (seg_len + 63) / 64;

                uint64_t phase_bits = seg_start % PRESIEVE_PERIOD;
                size_t sw = phase_bits >> 6;
                uint32_t bs = phase_bits & 63;

                if (bs == 0) {
                    std::memcpy(bitset, &tmpl[sw], num_words * sizeof(uint64_t));
                } else {
                    uint32_t rshift = 64 - bs;
                    for (size_t w = 0; w < num_words; ++w) {
                        bitset[w] = (tmpl[sw + w] >> bs) | (tmpl[sw + w + 1] << rshift);
                    }
                }

                if (offset == 1 && seg_start == 0) bitset[0] &= ~1ULL;
                if (seg_len % 64 != 0) bitset[num_words - 1] &= ((1ULL << (seg_len % 64)) - 1);

                // Küçük asallar (8x Unrolled)
                for (size_t j = 0; j < active_small; ++j) {
                    uint64_t idx = next_small[j];
                    if (idx >= seg_end) continue;
                    uint64_t p = small_primes[j];
                    uint64_t p8 = p * 8;
                    while (idx + p8 <= seg_end) {
                        uint64_t r0 = idx - seg_start;
                        uint64_t r1 = r0 + p;
                        uint64_t r2 = r1 + p;
                        uint64_t r3 = r2 + p;
                        uint64_t r4 = r3 + p;
                        uint64_t r5 = r4 + p;
                        uint64_t r6 = r5 + p;
                        uint64_t r7 = r6 + p;
                        bitset[r0 >> 6] &= ~(1ULL << (r0 & 63));
                        bitset[r1 >> 6] &= ~(1ULL << (r1 & 63));
                        bitset[r2 >> 6] &= ~(1ULL << (r2 & 63));
                        bitset[r3 >> 6] &= ~(1ULL << (r3 & 63));
                        bitset[r4 >> 6] &= ~(1ULL << (r4 & 63));
                        bitset[r5 >> 6] &= ~(1ULL << (r5 & 63));
                        bitset[r6 >> 6] &= ~(1ULL << (r6 & 63));
                        bitset[r7 >> 6] &= ~(1ULL << (r7 & 63));
                        idx += p8;
                    }
                    while (idx < seg_end) {
                        uint64_t rel = idx - seg_start;
                        bitset[rel >> 6] &= ~(1ULL << (rel & 63));
                        idx += p;
                    }
                    next_small[j] = idx;
                }

                // Flat Bucket içindeki Büyük Asalları erit
                int32_t curr = bucket_head[seg_id];
                while (curr != -1) {
                    int32_t nxt = bucket_pool[curr].next;
                    uint64_t rel = bucket_pool[curr].rel_idx;
                    uint64_t p = bucket_pool[curr].prime;
                    while (rel < seg_len) {
                        bitset[rel >> 6] &= ~(1ULL << (rel & 63));
                        rel += p;
                    }
                    uint64_t next_abs = seg_start + rel;
                    if (next_abs < max_idx) {
