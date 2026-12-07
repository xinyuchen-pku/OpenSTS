#ifndef OPENSTS_SANDBOX_CORE_H
#define OPENSTS_SANDBOX_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OpenSTSVector OpenSTSVector;

// Contiguous row-major buffers with one row per environment. Mask bytes are 0 or 1.
typedef struct OpenSTSObservations {
    float* entities;          // [N, 12, 12]
    float* candidates;        // [N, 12, 22]
    uint8_t* legal;           // [N, 12]
    float* context;           // [N, 10]
    float* private_features;  // [N, 2]
    uint8_t* macro;           // [N]
    uint64_t* steps;          // [N]
} OpenSTSObservations;

typedef struct OpenSTSOutcomes {
    double* rewards;  // [N]
    int32_t* info;    // [N, 7]: terminated, truncated, win, floor, HP, choice, card ID (-1 if absent)
} OpenSTSOutcomes;

// floors selects tier (1, 5, or 15); stratum is -1 for seeded selection or 0–2.
OpenSTSVector* opensts_vec_create(size_t count, int floors, int stratum, uint64_t max_steps);
void opensts_vec_destroy(OpenSTSVector* vec);

// The caller supplies valid row bounds and buffers. A row must be reset before use.
void opensts_vec_reset(OpenSTSVector* vec, size_t first, size_t count, const uint64_t* seeds,
                       const OpenSTSObservations* out);
// Steps the first count rows. Returns zero on success, or 1 + the first illegal row; no rows change on error.
size_t opensts_vec_step(OpenSTSVector* vec, size_t count, const int32_t* actions,
                        const OpenSTSObservations* out, const OpenSTSOutcomes* results);
void opensts_vec_observe(const OpenSTSVector* vec, size_t row, const OpenSTSObservations* out);

// Snapshots are caller-owned byte buffers of exactly opensts_snapshot_size() bytes.
// Rewind accepts snapshots from the same library, configuration and row. Refresh observations separately.
size_t opensts_snapshot_size(void);
void opensts_checkpoint(const OpenSTSVector* vec, size_t row, void* snapshot);
void opensts_rewind(OpenSTSVector* vec, size_t row, const void* snapshot);
void opensts_reseed(OpenSTSVector* vec, size_t row, uint64_t seed);

#ifdef __cplusplus
}
#endif
#endif
