#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <iomanip>
#include <bit>
#include <omp.h>
#include <primesieve.hpp>

constexpr size_t L1_BYTES = 32768;
constexpr size_t L1_BITS  = L1_BYTES * 8;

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
        if (std::gcd(r, 630ULL) == 1) {
            rays.push_back(r);
        }
    }
    return rays;
}

std::vector<uint64_t> getBasePrimes(uint64_t limit) {
    std::vector<uint8_t> is_prime(limit + 1, 1);
    std::vector<uint64_t> primes;
    for (uint64_t p = 2; p <= limit; ++p) {
        if (is_prime[p]) {
            if (p >= 11) primes.push_back(p);
            for (uint64_t i = p * p; i <= limit; i += p) is_prime[i] = 0;
        }
    }
    return primes;
}

uint64_t runMod630FullSieve(uint64_t limit) {
    if (limit < 2) return 0;

    uint64_t base_count = 0;
    if (limit >= 2) base_count++;
    if (limit >= 3) base_count++;
    if (limit >= 5) base_count++;
    if (limit >= 7) base_count++;

    const std::vector<uint64_t> rays = generateMod630Rays();
    uint64_t sqrt_lim = static_cast<uint64_t>(std::sqrt(limit)) + 1;
    std::vector<uint64_t> primes = getBasePrimes(sqrt_lim);
    size_t num_primes = primes.size();

    std::vector<uint64_t> inv630(num_primes);
    for (size_t j = 0; j < num_primes; ++j) {
        inv630[j] = modInverse(630 % primes[j], primes[j]);
    }

    uint64_t ray_primes_found = 0;

    #pragma omp parallel for reduction(+:ray_primes_found) schedule(dynamic, 1)
    for (size_t r = 0; r < rays.size(); ++r) {
        uint64_t offset = rays[r];
        if (offset > limit) continue;

        uint64_t max_idx = ((limit - offset) / 630) + 1;
        uint64_t local_count = 0;
        alignas(64) uint64_t bitset[L1_BYTES / 8];

        std::vector<uint64_t> next_idx(num_primes);
        for (size_t j = 0; j < num_primes; ++j) {
            uint64_t p = primes[j];
            uint64_t rem = (p - (offset % p)) % p;
            uint64_t start = (rem * inv630[j]) % p;
            if (offset + 630 * start == p) start += p;
            next_idx[j] = start;
        }

        for (uint64_t seg_start = 0; seg_start < max_idx; seg_start += L1_BITS) {
            uint64_t seg_end = std::min(seg_start + L1_BITS, max_idx);
            uint64_t seg_len = seg_end - seg_start;
            size_t num_words = (seg_len + 63) / 64;

            for (size_t w = 0; w < num_words; ++w) bitset[w] = ~0ULL;

            if (offset == 1 && seg_start == 0) {
                bitset[0] &= ~1ULL;
            }

            if (seg_len % 64 != 0) {
                bitset[num_words - 1] &= ((1ULL << (seg_len % 64)) - 1);
            }

            for (size_t j = 0; j < num_primes; ++j) {
                uint64_t p = primes[j];
                uint64_t idx = next_idx[j];
                while (idx < seg_end) {
                    uint64_t rel = idx - seg_start;
                    bitset[rel >> 6] &= ~(1ULL << (rel & 63));
                    idx += p;
                }
                next_idx[j] = idx;
            }

            for (size_t w = 0; w < num_words; ++w) {
                local_count += std::popcount(bitset[w]);
            }
        }
        ray_primes_found += local_count;
    }

    return base_count + ray_primes_found;
}

int main() {
    const uint64_t LIMIT = 10'000'000'000ULL;

    std::cout << "=================================================================\n";
    std::cout << "  PrimeRace-Bench: Mod-630 (144-Ray) vs Kim Walisch primesieve\n";
    std::cout << "=================================================================\n";
    std::cout << "Hedef Aralik   : 1 -> " << LIMIT << " (10 Milyar)\n";
    std::cout << "CPU Cekirdek   : " << omp_get_max_threads() << " Thread\n\n";

    auto t1_start = std::chrono::high_resolution_clock::now();
    uint64_t my_primes = runMod630FullSieve(LIMIT);
    auto t1_end = std::chrono::high_resolution_clock::now();
    double my_ms = std::chrono::duration<double, std::milli>(t1_end - t1_start).count();

    auto t2_start = std::chrono::high_resolution_clock::now();
    uint64_t ps_primes = primesieve::count_primes(0, LIMIT);
    auto t2_end = std::chrono::high_resolution_clock::now();
    double ps_ms = std::chrono::duration<double, std::milli>(t2_end - t2_start).count();

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "[1] Mod-630 (144 Ray) : " << std::setw(9) << my_ms << " ms | Asal: " << my_primes << "\n";
    std::cout << "[2] primesieve        : " << std::setw(9) << ps_ms << " ms | Asal: " << ps_primes << "\n\n";

    if (my_primes == ps_primes) {
        std::cout << "[DOGRULAMA] %100 Matematiksel Esitlik Saglandi (" << my_primes << " asal)!\n";
        std::cout << "[HIZ ORANI] primesieve / Mod-630 = " << (ps_ms / my_ms) << "x\n";
    } else {
        std::cout << "[HATA] Sayim farki olustu!\n";
    }

    return 0;
}
