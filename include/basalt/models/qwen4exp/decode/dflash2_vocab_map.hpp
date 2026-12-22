// include/basalt/models/qwen4exp/decode/dflash2_vocab_map.hpp - device id map and context-row upload staging for a block
// drafter's int8 top-k head (shared by DFlash 2 and DMTP).
#pragma once

#include "basalt/kernels/head_topk.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

/// Owns the device row-id map (`base` listed tokens, `Dflash2CtxRows::kRows` context rows, `-1` padding to a multiple of
/// 128) and pinned staging for async context-row uploads ahead of `head_topk::run`.
class Dflash2VocabMap {
public:
    Dflash2VocabMap() = default;
    ~Dflash2VocabMap() { reset(); }
    Dflash2VocabMap(const Dflash2VocabMap&) = delete;
    Dflash2VocabMap& operator=(const Dflash2VocabMap&) = delete;

    /// The device bytes an int8 top-k head allocates for `vocab` and up to `max_columns` scored columns (top-k scratch,
    /// plus the row-id map when `vocab` is listed).
    static uint64_t plan_bytes(const FileRange& vocab, int64_t n_vocab, int top_k, int max_columns) {
        std::vector<int32_t> base;
        std::string err;
        if (dflash2_head_mode(vocab.empty() ? 0 : vocab.size()) == Dflash2Head::Listed &&
            dflash2_read_list(vocab, n_vocab, top_k, base, err)) {
            const int64_t rows = dflash2_listed_rows((int64_t) base.size());
            return kernels::head_topk::scratch_bytes(rows, max_columns) + (uint64_t) rows * 4;
        }
        return kernels::head_topk::scratch_bytes(n_vocab, max_columns);
    }

    /// Initializes the map from `vocab` when non-empty (leaving the map off when empty); refuses a malformed list.
    bool init(const FileRange& vocab, int64_t n_vocab, int top_k, const char* tag, std::string& err) {
        reset();
        if (dflash2_head_mode(vocab.empty() ? 0 : vocab.size()) != Dflash2Head::Listed) return true;
        std::vector<int32_t> base;
        if (!dflash2_read_list(vocab, n_vocab, top_k, base, err, tag)) return false;
        n_base_ = (int64_t) base.size();
        n_rows_ = dflash2_listed_rows(n_base_);
        bool ok = cudaMalloc(&map_, (size_t) n_rows_ * 4) == cudaSuccess;
        if (ok && cudaHostAlloc((void**) &h_stage_, (size_t) Dflash2CtxRows::kRows * 4, cudaHostAllocDefault) != cudaSuccess) {
            h_stage_ = nullptr;
            ok = false;
        }
        if (ok && cudaEventCreateWithFlags(&stage_done_, cudaEventDisableTiming) != cudaSuccess) {
            stage_done_ = nullptr;
            ok = false;
        }
        if (!ok) {
            (void) cudaGetLastError();
            reset();
            err = std::string(tag) + ": out of device memory for the draft vocabulary";
            return false;
        }
        ctx_.reset(n_vocab, base.data(), n_base_);
        if (cudaMemcpy(map_, base.data(), (size_t) n_base_ * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemset(map_ + n_base_, 0xff, (size_t) (n_rows_ - n_base_) * 4) != cudaSuccess) {   // -1: unused
            (void) cudaGetLastError();
            reset();
            err = std::string(tag) + ": the draft vocabulary's map did not reach the device";
            return false;
        }
        const std::string area = std::string("basalt ") + tag;
        basalt::log::info(area.c_str(), "draft head over %lld listed tokens and %lld context rows", (long long) n_base_,
                          (long long) Dflash2CtxRows::kRows);
        return true;
    }

    /// Releases device and host resources; drains any in-flight staging copy first.
    void reset() {
        if (stage_pending_ && stage_done_ != nullptr) (void) cudaEventSynchronize(stage_done_);
        stage_pending_ = false;
        if (stage_done_ != nullptr) { cudaEventDestroy(stage_done_); stage_done_ = nullptr; }
        if (h_stage_ != nullptr) { cudaFreeHost(h_stage_); h_stage_ = nullptr; }
        if (map_ != nullptr) { cudaFree(map_); map_ = nullptr; }
        n_base_ = 0;
        n_rows_ = 0;
    }

    // Only at a single-slot request boundary, after retiring draft scratch.
    bool inherit_fifo(Dflash2VocabMap* source, bool trace, std::string& err) {
        if (!on() || source == this) return true;
        if (!drain_upload("dflash2", err)) return false;
        if (!source || !source->on()) {
            const std::lock_guard<std::mutex> lock(ctx_mu_);
            ctx_.inherit_fifo(nullptr);
            return true;
        }
        const std::scoped_lock lock(ctx_mu_, source->ctx_mu_);
        const auto count = source->ctx_.size();
        const auto kept = ctx_.inherit_fifo(&source->ctx_);
        if (trace) basalt::log::info("basalt dflash2", "fifo source=%lld kept=%lld filtered=%lld",
                                     (long long) count, (long long) kept, (long long) (count - kept));
        return true;
    }

    int neutralize(std::vector<float>& bias, const std::vector<bool>& explicit_ids) {
        const std::lock_guard<std::mutex> lock(ctx_mu_);
        return ctx_.neutralize(bias, explicit_ids);
    }

    /// Notes a prompt's latest unlisted tokens into the context ring (safe beside concurrent `send` calls).
    void note_prompt(const int32_t* ids, int64_t n) {
        if (map_ == nullptr || ids == nullptr) return;
        const std::lock_guard<std::mutex> lock(ctx_mu_);
        ctx_.note_prompt(ids, n);
    }

    /// Notes `anchors` (n >= 0) and uploads any newly noted context rows into `map_` on `s`, ahead of the draft.
    bool send(const int32_t* anchors, int n, cudaStream_t s, const char* tag, std::string& err) {
        if (!drain_upload(tag, err)) return false;
        Dflash2CtxRows::Upload u;
        {
            const std::lock_guard<std::mutex> lock(ctx_mu_);
            for (int i = 0; i < n; ++i) ctx_.note(anchors[i]);
            u = ctx_.stage(h_stage_);
            if (u.spans == 0 && ctx_.busy()) {
                err = std::string(tag) + ": the context rows' staging is lost";
                return false;
            }
        }
        if (u.spans == 0) return true;
        bool ok = true;
        for (int k = 0; k < u.spans; ++k)
            ok = ok && cudaMemcpyAsync(map_ + n_base_ + u.first[k], h_stage_ + u.first[k], (size_t) u.n[k] * 4,
                                       cudaMemcpyHostToDevice, s) == cudaSuccess;
        if (!ok || cudaEventRecord(stage_done_, s) != cudaSuccess) {
            // a queued copy may still read the staging: it is free again only once the stream has drained
            (void) cudaGetLastError();
            if (cudaStreamSynchronize(s) == cudaSuccess) {
                const std::lock_guard<std::mutex> lock(ctx_mu_);
                ctx_.released();
            }
            err = std::string(tag) + ": the context rows' upload failed";
            return false;
        }
        stage_pending_ = true;
        const std::lock_guard<std::mutex> lock(ctx_mu_);
        ctx_.sent(u);
        return true;
    }

    bool on() const { return map_ != nullptr; }
    const int32_t* map() const { return map_; }
    std::string diagnostic_path(const int32_t* draft, const int32_t* target, int n) {
        const std::lock_guard<std::mutex> lock(ctx_mu_);
        return ctx_.diagnostic_path(draft, target, n);
    }

    int64_t rows() const { return n_rows_; }

private:
    bool drain_upload(const char* tag, std::string& err) {
        if (stage_pending_) {   // the last upload's copies read the staging until the stream passes its event
            if (cudaEventSynchronize(stage_done_) != cudaSuccess) {
                err = std::string(tag) + ": the context rows' upload failed";
                return false;
            }
            stage_pending_ = false;
            const std::lock_guard<std::mutex> lock(ctx_mu_);
            ctx_.released();
        }
        return true;
    }
    int32_t* map_ = nullptr;
    int64_t n_base_ = 0, n_rows_ = 0;
    Dflash2CtxRows ctx_;
    std::mutex ctx_mu_;
    int32_t* h_stage_ = nullptr;
    cudaEvent_t stage_done_ = nullptr;
    bool stage_pending_ = false;
};

}  // namespace basalt::core
