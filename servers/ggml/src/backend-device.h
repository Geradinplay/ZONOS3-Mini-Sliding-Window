// Backend device selection shared by the model loaders.
#pragma once

#include "ggml-backend.h"
#include <cstdlib>
#include <cstring>
#include <cstdio>

// --gpu picks a discrete GPU, else an integrated one, else the CPU. ggml reports
// unified-memory GPUs (AMD APUs and Intel iGPUs on Vulkan, for example) as IGPU
// rather than GPU, so asking for GPU alone silently falls back to the CPU there.
static inline ggml_backend_dev_t zonos3_backend_device(bool use_gpu) {
    // Explicit requests must never silently fall back to CPU or another GPU backend.
    // CPU-only auxiliary decoders remain CPU even when the backbone is on a GPU.
    const char * requested = std::getenv("ZONOS3_BACKEND");
    if (use_gpu && requested && *requested && std::strcmp(requested, "auto")) {
        const char * registry = !std::strcmp(requested, "vulkan") ? "Vulkan"
                             : !std::strcmp(requested, "cuda") ? "CUDA"
                             : !std::strcmp(requested, "cpu") ? "CPU" : nullptr;
        if (registry) {
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                auto candidate = ggml_backend_dev_get(i);
                const auto type = ggml_backend_dev_type(candidate);
                const bool gpu = type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
                if ((gpu || !std::strcmp(registry, "CPU")) &&
                    !std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(candidate)), registry)) return candidate;
            }
        }
        std::fprintf(stderr, "zonos3: requested backend '%s' is unavailable; refusing fallback\n", requested);
        return nullptr;
    }
    ggml_backend_dev_t dev = nullptr;
    if (use_gpu) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (use_gpu && !dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    return dev;
}

static inline bool zonos3_backend_is_gpu(ggml_backend_dev_t dev) {
    const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
    return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}
