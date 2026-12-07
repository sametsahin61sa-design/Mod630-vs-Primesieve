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

// AVX-512 / L1 Veri Önbellek Segmenti: 32 KB (262.144 bit)
constexpr size_t L1_BYTES = 32768;
constexpr size_t L1_BITS  = L1_BYTES * 8;

// Pre-Sieve Çarpanları: 11 * 13 * 17 * 19 * 23 = 1.062.347 bit
constexpr uint64_t PRESIEVE_PERIOD = 11ULL * 13ULL * 17ULL * 19ULL * 23ULL;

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
            if (p >= 29) primes.push_back(p); // 11..23 arası Pre-Sieve'de
            for (uint64_t i = p * p; i <= limit; i += p) is_prime[i] = 0;
        }
    }
    return primes;
}

uint64_t runMod630UltraSieveV5(uint64_t limit) {
    if (limit < 2) return 0;

    uint64_t base_count = 0;
    const uint64_t small_bases[] = {2, 3, 5, 7, 11, 13, 17, 19, 23};
    for (uint64_t sp : small_bases) {
        if (limit >= sp) base_count++;
    }

    const std::vector<uint64_t> rays = generateMod630Rays();
    uint64_t sqrt_lim = static_cast<uint64_t>(std::sqrt(limit)) + 1;
    std::vector<uint64_t> primes = getBasePrimes(sqrt_lim);
    const size_t num_primes = primes.size();

    // Tüm modüler tersler ve p^2 alt sınırları 1 kez hesaplanır
    std::vector<uint64_t> inv630(num_primes);
    std::vector<uint64_t> p_sq(num_primes);
    for (size_t j = 0; j < num_primes; ++j) {
        inv630[j] = modInverse(630 % primes[j], primes[j]);
        p_sq[j]   = primes[j] * primes[j];
    }

    const uint64_t inv11 = modInverse(630 % 11, 11);
    const uint64_t inv13 = modInverse(630 % 13, 13);
    const uint64_t inv17 = modInverse(630 % 17, 17);
    const uint64_t inv19 = modInverse(630 % 19, 19);
    const uint64_t inv23 = modInverse(630 % 23, 23);

    uint64_t ray_primes_found = 0;

    #pragma omp parallel reduction(+:ray_primes_found)
    {
        // Çekirdek (Thread) başına SADECE 1 KEZ bellek ayrılır (Zero-Allocation!)
        constexpr size_t TEMPLATE_BITS = PRESIEVE_PERIOD + L1_BITS + 128;
        constexpr size_t TEMPLATE_WORDS = (TEMPLATE_BITS + 63) / 64;
        std::vector<uint64_t> tmpl(TEMPLATE_WORDS);
        std::vector<uint64_t> next_idx(num_primes);
        alignas(64) uint64_t bitset[L1_BYTES / 8];

        #pragma omp for schedule(dynamic, 1)
        for (size_t r = 0; r < rays.size(); ++r) {
            uint64_t offset = rays[r];
            if (offset > limit) continue;

            uint64_t max_idx = ((limit - offset) / 630) + 1;
            uint64_t local_count = 0;

            // 1. Pre-Sieve şablonunu doldur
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

            // 2. p^2 Optimizasyonlu Başlangıç İndeksleri
            // Bir bileşik sayı en erken p^2 değerinde elenir! p'den p^2'ye kadar olan katları başka küçük asallar zaten silmiştir.
            size_t active_primes = 0;
            for (size_t j = 0; j < num_primes; ++j) {
                uint64_t p = primes[j];
                uint64_t sq = p_sq[j];
                if (sq > limit) break;

                uint64_t start_val = (sq > offset) ? sq : offset;
                uint64_t min_idx = (start_val - offset + 629) / 630;

                uint64_t rem = (p - (offset % p)) % p;
                uint64_t first_hit = (rem * inv630[j]) % p;

                if (first_hit < min_idx) {
                    uint64_t diff = min_idx - first_hit;
                    first_hit += ((diff + p - 1) / p) * p;
                }
                if (first_hit < max_idx) {
                    next_idx[active_primes] = first_hit;
                    // Primes dizisini thread içinde bozmamak için sadece aktif olanları indeksle
                    active_primes++;
                } else {
                    next_idx[active_primes] = max_idx;
                    active_primes++;
                }
            }

            // 3. L1 Segment Döngüsü
            for (uint64_t seg_start = 0; seg_start < max_idx; seg_start += L1_BITS) {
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

                // Sıcak Eleme Döngüsü (8x Loop Unrolled)
                for (size_t j = 0; j < active_primes; ++j) {
                    uint64_t idx = next_idx[j];
                    if (idx >= seg_end) continue; // Segmenti atla (Branch predictor dostu)

                    uint64_t p = primes[j];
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
                    next_idx[j] = idx;
                }

                // AVX-512 / Donanım POPCNT
                uint64_t seg_count = 0;
                #pragma omp simd reduction(+:seg_count)
                for (size_t w = 0; w < num_words; ++w) {
                    seg_count += std::popcount(bitset[w]);
                }
                local_count += seg_count;
            }
            ray_primes_found += local_count;
        }
    }

    return base_count + ray_primes_found;
}

int main() {
    const uint64_t LIMIT = 10'000'000'000ULL;

    std::cout << "=================================================================\n";
    std::cout << "  PrimeRace-Bench V5: Mod-630 Zero-Alloc Ultra vs primesieve\n";
    std::cout << "=================================================================\n";
    std::cout << "Hedef Aralik   : 1 -> " << LIMIT << " (10 Milyar)\n";
    std::cout << "CPU Cekirdek   : " << omp_get_max_threads() << " Thread\n\n";

    auto t1_start = std::chrono::high_resolution_clock::now();
    uint64_t my_primes = runMod630UltraSieveV5(LIMIT);
    auto t1_end = std::chrono::high_resolution_clock::now();
    double my_ms = std::chrono::duration<double, std::milli>(t1_end - t1_start).count();

    auto t2_start = std::chrono::high_resolution_clock::now();
    uint64_t ps_primes = primesieve::count_primes(0, LIMIT);
    auto t2_end = std::chrono::high_resolution_clock::now();
    double ps_ms = std::chrono::duration<double, std::milli>(t2_end - t2_start).count();

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "[1] Mod-630 V5 Ultra  : " << std::setw(9) << my_ms << " ms | Asal: " << my_primes << "\n";
    std::cout << "[2] primesieve        : " << std::setw(9) << ps_ms << " ms | Asal: " << ps_primes << "\n\n";

    if (my_primes == ps_primes) {
        std::cout << "[DOGRULAMA] %100 Matematiksel Esitlik Saglandi (" << my_primes << " asal)!\n";
        std::cout << "[HIZ ORANI] primesieve / Mod-630 = " << (ps_ms / my_ms) << "x\n";
    } else {
        std::cout << "[HATA] Sayim farki olustu!\n";
    }

    return 0;
}
