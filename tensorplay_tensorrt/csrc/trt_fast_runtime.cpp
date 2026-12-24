// Copyright 2026 TensorPlay Authors
// SPDX-License-Identifier: Apache-2.0
//
// Zero-overhead C++20 native TensorRT runtime + native CUDA Graph engine
// for tensorplay-tensorrt.  Eliminates Python per-tensor set_tensor_address()
// loops and captures/replays CUDA Graphs directly via cudaGraphLaunch().

#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

class SilentLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kERROR) {
            std::fprintf(stderr, "[tp_trt_cpp] %s\n", msg);
        }
    }
};

SilentLogger& get_logger() {
    static SilentLogger logger;
    return logger;
}

struct CppTrtRunner {
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;

    // Native C++20 CUDA Graph state (captured on dedicated non-default stream).
    cudaStream_t graph_stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    std::vector<void*> captured_ptrs;

    void reset_graph() {
        if (graph_exec) {
            cudaGraphExecDestroy(graph_exec);
            graph_exec = nullptr;
        }
        if (graph) {
            cudaGraphDestroy(graph);
            graph = nullptr;
        }
        captured_ptrs.clear();
    }

    ~CppTrtRunner() {
        reset_graph();
        if (graph_stream) {
            cudaStreamDestroy(graph_stream);
            graph_stream = nullptr;
        }
    }
};

}  // namespace

extern "C" {

void* tp_trt_create(const void* engine_bytes, std::size_t nbytes) {
    if (!engine_bytes || nbytes == 0) {
        return nullptr;
    }
    auto handle = std::make_unique<CppTrtRunner>();
    handle->runtime.reset(nvinfer1::createInferRuntime(get_logger()));
    if (!handle->runtime) {
        return nullptr;
    }
    handle->engine.reset(handle->runtime->deserializeCudaEngine(engine_bytes, nbytes));
    if (!handle->engine) {
        return nullptr;
    }
    handle->context.reset(handle->engine->createExecutionContext());
    if (!handle->context) {
        return nullptr;
    }
    if (cudaStreamCreateWithFlags(&handle->graph_stream, cudaStreamNonBlocking) != cudaSuccess) {
        handle->graph_stream = nullptr;
    }
    return handle.release();
}

void tp_trt_destroy(void* raw) {
    delete static_cast<CppTrtRunner*>(raw);
}

int tp_trt_enqueue_v3(
    void* raw,
    int n_io,
    const char* const* names,
    void* const* ptrs,
    std::uintptr_t cuda_stream_addr
) {
    auto* r = static_cast<CppTrtRunner*>(raw);
    if (!r || !r->context) {
        return -1;
    }
    for (int i = 0; i < n_io; ++i) {
        if (!r->context->setTensorAddress(names[i], ptrs[i])) {
            return -2;
        }
    }
    auto stream = reinterpret_cast<cudaStream_t>(cuda_stream_addr);
    return r->context->enqueueV3(stream) ? 0 : -3;
}

int tp_trt_run_graphed(
    void* raw,
    int n_io,
    const char* const* names,
    void* const* ptrs,
    std::uintptr_t caller_stream_addr
) {
    auto* r = static_cast<CppTrtRunner*>(raw);
    if (!r || !r->context) {
        return -1;
    }
    // Always replay on the caller's stream (including stream 0 = nullptr) so
    // downstream ops, out.clone(), and CUDA timing events stay strictly ordered.
    // Capture still uses the dedicated non-blocking graph_stream.
    cudaStream_t replay_stream = reinterpret_cast<cudaStream_t>(caller_stream_addr);

    bool ptrs_match = (r->graph_exec != nullptr)
        && (static_cast<int>(r->captured_ptrs.size()) == n_io);
    if (ptrs_match) {
        for (int i = 0; i < n_io; ++i) {
            if (r->captured_ptrs[i] != ptrs[i]) {
                ptrs_match = false;
                break;
            }
        }
    }

    if (!ptrs_match) {
        r->reset_graph();
        for (int i = 0; i < n_io; ++i) {
            if (!r->context->setTensorAddress(names[i], ptrs[i])) {
                return -2;
            }
        }
        cudaStream_t cap_stream = r->graph_stream ? r->graph_stream : replay_stream;
        // Warm up once before capturing.
        if (!r->context->enqueueV3(cap_stream)) {
            return -3;
        }
        if (cudaStreamSynchronize(cap_stream) != cudaSuccess) {
            return -4;
        }
        if (cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            return -5;
        }
        const bool ok = r->context->enqueueV3(cap_stream);
        if (cudaStreamEndCapture(cap_stream, &r->graph) != cudaSuccess || !ok) {
            r->reset_graph();
            return -6;
        }
#if CUDART_VERSION >= 12000
        if (cudaGraphInstantiate(&r->graph_exec, r->graph, 0) != cudaSuccess) {
#else
        if (cudaGraphInstantiate(&r->graph_exec, r->graph, nullptr, nullptr, 0) != cudaSuccess) {
#endif
            r->reset_graph();
            return -7;
        }
        r->captured_ptrs.assign(ptrs, ptrs + n_io);
    }

    if (cudaGraphLaunch(r->graph_exec, replay_stream) != cudaSuccess) {
        return -8;
    }
    return 0;
}

}  // extern "C"
