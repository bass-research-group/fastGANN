#pragma once

#include <algorithm>

#include "search/search_types.cuh"

/*-------------------------------------------- adaptive policy --------------------------------------------*/
/**
 * @brief Neighbors of one parent kept at pruning ratio rho (fraction pruned, clamped to [0, 1]), the rho term of
 * keep_count_for_expander: ceil(max_degree * (1 - rho)), clamped to [1, max_degree].
 */
__host__ __device__ inline uint32_t keep_count_per_parent(uint32_t max_degree, float rho) {
    const float keep_fraction = clamp_to(1.0f - rho, 0.0f, 1.0f);
    const int keep_count = static_cast<int>(ceilf(static_cast<float>(max_degree) * keep_fraction));
    return static_cast<uint32_t>(clamp_to(keep_count, 1, static_cast<int>(max_degree)));
}

/**
 * @brief Distance of the K-th beam entry, loosened by 3% of its magnitude, the cutoff that tightens the per-parent
 * keep count: d + 0.03 * |d| for d at position min(K, beam_sz) - 1, or FLT_MAX while the last beam slot is empty.
 */
static __device__ __forceinline__ DISTANCE_T get_current_kth_cutoff(
    int K, int beam_sz, const INDEX_T* topk_index, const DISTANCE_T* topk_distance) {
    if (topk_index[beam_sz - 1] == MAX_INDEX) return FLT_MAX;
    const uint32_t kth_pos = ((K < beam_sz) ? static_cast<uint32_t>(K) : static_cast<uint32_t>(beam_sz)) - 1;
    return topk_distance[kth_pos] + 0.03f * fabsf(topk_distance[kth_pos]);
}

/**
 * @brief Count consecutive iterations with an unchanged beam head, the phase-switch signal.
 * @param current_top1 receives the beam head with the expanded bit cleared
 * @return previous_state.top1_stall_iters + 1 when the head is unchanged after the first policy update, else 0
 */
static __device__ __forceinline__ int update_head_stall_counter(
    const INDEX_T* topk_index, const GPUAdaptiveSearchState& previous_state, INDEX_T* current_top1) {
    *current_top1 = topk_index[0] & 0x7fffffffu;
    if (previous_state.policy_iters > 0 && *current_top1 == previous_state.top1_node) {
        return previous_state.top1_stall_iters + 1;
    }
    return 0;
}

/**
 * @brief Record the distance of the last selected parent (keep_expanding >= 1) as the current expander distance, for
 * update_expander_progress; the previous current distance, or entry_distance when there is none, becomes the last.
 */
static __device__ __forceinline__ void record_selected_expander_dist(
    uint32_t keep_expanding, const DISTANCE_T* parent_distance_list, GPUAdaptiveSearchState* state) {
    const DISTANCE_T selected_expander_distance = parent_distance_list[keep_expanding - 1];
    const bool have_previous_expander =
        isfinite(state->current_expander_distance) && state->current_expander_distance < FLT_MAX;
    state->last_expander_distance = have_previous_expander
        ? state->current_expander_distance : state->entry_distance;
    state->current_expander_distance = selected_expander_distance;
}

/**
 * @brief Expander progress since the previous iteration, the rate that raises phase-1 rho.
 *
 * Writes the resolved distances: a missing last distance falls back to entry_distance, a missing current one to the
 * last.
 * @return (last - current) / |entry_distance| within [0, 1], or 0 when not finite
 */
static __device__ __forceinline__ float update_expander_progress(
    const GPUAdaptiveSearchState& previous_state,
    DISTANCE_T* last_expander_distance, DISTANCE_T* current_expander_distance) {
    const DISTANCE_T entry_distance = previous_state.entry_distance;
    const bool have_last_expander =
        isfinite(previous_state.last_expander_distance) && previous_state.last_expander_distance < FLT_MAX;
    const bool have_current_expander =
        isfinite(previous_state.current_expander_distance) && previous_state.current_expander_distance < FLT_MAX;
    *last_expander_distance = have_last_expander ? previous_state.last_expander_distance : entry_distance;
    *current_expander_distance = have_current_expander
        ? previous_state.current_expander_distance : *last_expander_distance;

    const float denom = fabsf(static_cast<float>(entry_distance));
    if (!isfinite(*last_expander_distance) || !isfinite(*current_expander_distance) ||
        !isfinite(entry_distance) || denom <= 1.0e-20f) {
        return 0.0f;
    }

    const float progress = static_cast<float>(*last_expander_distance - *current_expander_distance) / denom;
    if (!isfinite(progress) || progress <= 0.0f) return 0.0f;
    return progress < 1.0f ? progress : 1.0f;
}

/** @brief Next policy state in phase 2: theta parents at phase2_rho, with warmup_done set. */
static __device__ __forceinline__ GPUAdaptiveSearchState apply_stage2_state(
    INDEX_T current_top1, int head_stall_iters, DISTANCE_T last_expander_distance, DISTANCE_T current_expander_distance,
    const GPUAdaptiveSearchState& previous_state, float phase2_rho, int theta) {
    GPUAdaptiveSearchState state = previous_state;

    state.top1_node = current_top1;
    state.top1_stall_iters = head_stall_iters;
    state.warmup_done = true;
    state.last_expander_distance = last_expander_distance;
    state.current_expander_distance = current_expander_distance;

    state.adaptive_spec_degree = theta;
    state.adaptive_rho = phase2_rho;
    state.policy_iters = previous_state.policy_iters + 1;
    return state;
}

/**
 * @brief Next policy state in phase 1: PHASE1_THETA parents, rho raised by expander progress.
 *
 * rho starts at phase1_rho (per graph degree) and grows by distance_reduction_rate (from update_expander_progress)
 * times the span up to phase2_rho; an initial rho at or above phase2_rho holds, so phase 1 never prunes past where it
 * starts. It stays at least 0.
 */
static __device__ __forceinline__ GPUAdaptiveSearchState update_adaptive_state(
    INDEX_T current_top1, int head_stall_iters, DISTANCE_T last_expander_distance,
    DISTANCE_T current_expander_distance, float distance_reduction_rate,
    const GPUAdaptiveSearchState& previous_state, float phase2_rho, float phase1_rho) {
    GPUAdaptiveSearchState state = previous_state;

    state.top1_node = current_top1;
    state.top1_stall_iters = head_stall_iters;
    state.warmup_done = false;
    state.last_expander_distance = last_expander_distance;
    state.current_expander_distance = current_expander_distance;

    const float tune_span = fmaxf(phase2_rho - phase1_rho, 0.0f);
    const float base_prune = previous_state.policy_iters == 0
        ? phase1_rho
        : previous_state.adaptive_rho;
    const float rho_delta = tune_span * distance_reduction_rate;
    const float next_prune_cap = fmaxf(phase2_rho, phase1_rho);
    const float next_prune = clamp_to(base_prune + rho_delta, 0.0f, next_prune_cap);

    state.adaptive_spec_degree = static_cast<int>(PHASE1_THETA);
    state.adaptive_rho = next_prune;
    state.policy_iters = previous_state.policy_iters + 1;
    return state;
}

/** @brief Policy state before the first iteration: phase 1 at PHASE1_THETA parents and rho0, no expander seen yet. */
static __device__ __forceinline__ GPUAdaptiveSearchState policy_init(float rho0) {
    return GPUAdaptiveSearchState{static_cast<int>(PHASE1_THETA), rho0, 0, MAX_INDEX, 0, false, FLT_MAX, FLT_MAX, FLT_MAX};
}

/**
 * @brief One policy update at the start of an iteration, by one thread: track the beam head and the expander progress,
 * then switch to phase 2 once the head stalls TOP1_WARMUP_STALL_ITERS iterations, else retune the phase-1 rho.
 */
static __device__ __forceinline__ void policy_step(const INDEX_T* topk_index, float phase2_rho, float phase1_rho,
                                                  int theta, GPUAdaptiveSearchState* state) {
    INDEX_T top1 = MAX_INDEX;
    const int stall = update_head_stall_counter(topk_index, *state, &top1);
    DISTANCE_T last = FLT_MAX;
    DISTANCE_T current = FLT_MAX;
    const float rate = update_expander_progress(*state, &last, &current);
    if (state->warmup_done || stall >= TOP1_WARMUP_STALL_ITERS) {
        *state = apply_stage2_state(top1, stall, last, current, *state, phase2_rho, theta);
    } else {
        *state = update_adaptive_state(top1, stall, last, current, rate, *state, phase2_rho, phase1_rho);
    }
}

/**
 * @brief Neighbors one parent keeps after pruning, used by every expansion path.
 *
 * Phase 1 keeps ceil(active * (1 - rho)), falling from PHASE1_KEEP to PHASE2_KEEP as rho rises; phase 2 keeps
 * PHASE2_KEEP. A valid kth cutoff tightens either to kth_near_count, the estimates within the cutoff. The result
 * lies in [1, active_neighbors].
 */
static __device__ __forceinline__ int keep_count_for_expander(
    uint32_t active_neighbors, const GPUAdaptiveSearchState& state,
    bool kth_cutoff_valid = false, uint32_t kth_near_count = 0) {
    const int active_count = static_cast<int>(active_neighbors);
    int keep = state.warmup_done ? clamp_to(PHASE2_KEEP, 1, active_count)
                                 : static_cast<int>(keep_count_per_parent(active_neighbors, state.adaptive_rho));
    if (kth_cutoff_valid) keep = clamp_to(static_cast<int>(kth_near_count), 1, keep);
    return keep;
}

/**
 * @brief Pick up to limit unexpanded beam entries as parents in rank order; called by pick_step.
 *
 * Every lane of warp 0 calls it: lane l checks positions l, l + 32, and so on. Empty slots hold MAX_INDEX, whose
 * expanded bit is set, so they are never picked.
 * @param beam beam node indices; the most significant bit flags expanded and is set on picks
 * @return number of parents picked, at most limit
 */
static __device__ __forceinline__ uint32_t pick_parents(
    int limit, int beamsize, INDEX_T *beam, const DISTANCE_T *beamdist, INDEX_T *nodes, DISTANCE_T *dists) {
    constexpr INDEX_T EXPANDED = 0x80000000;
    const uint32_t lane = tidx() & (WARP_SIZE - 1);
    const uint32_t below = (1u << lane) - 1u;
    uint32_t picked = 0;
    for (int base = 0; base < beamsize; base += WARP_SIZE) {
        const int j = base + static_cast<int>(lane);
        INDEX_T node = MAX_INDEX;
        if (j < beamsize) node = beam[j];
        const bool fresh = j < beamsize && (node & EXPANDED) == 0;
        const uint32_t mask = __ballot_sync(FULL_MASK, fresh);

        // fresh lanes take consecutive parent slots in rank order
        if (fresh) {
            const uint32_t slot = picked + __popc(mask & below);
            if (slot < static_cast<uint32_t>(limit)) {
                beam[j] = node | EXPANDED;
                nodes[slot] = node;
                dists[slot] = beamdist[j];
            }
        }
        picked += __popc(mask);
        if (picked >= static_cast<uint32_t>(limit)) return static_cast<uint32_t>(limit);
    }
    return picked;
}
