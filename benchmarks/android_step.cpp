#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static void read_exact(std::ifstream& file, void* data, std::size_t bytes) {
    if (!file.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("fixture is truncated");
    }
}

static double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    return values.size() % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2.0;
}

int main(int argc, char** argv) try {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s step.onnx fixture.bin threads runs\n", argv[0]);
        return 2;
    }
    const int threads = std::stoi(argv[3]);
    const int runs = std::stoi(argv[4]);
    if (threads < 1 || runs < 1) throw std::invalid_argument("threads and runs must be positive");

    std::ifstream fixture(argv[2], std::ios::binary);
    if (!fixture) throw std::runtime_error("cannot open fixture");
    std::int32_t points = 0;
    read_exact(fixture, &points, sizeof(points));
    if (points <= 0 || points > 1200) throw std::runtime_error("invalid point count");
    const std::size_t count = static_cast<std::size_t>(points);
    std::vector<float> z0(count * 3), sc0(count * 3), progress(count), duration(count);
    std::vector<std::int64_t> character(count), previous(count), next(count), phase(count);
    read_exact(fixture, z0.data(), z0.size() * sizeof(float));
    read_exact(fixture, sc0.data(), sc0.size() * sizeof(float));
    read_exact(fixture, progress.data(), progress.size() * sizeof(float));
    read_exact(fixture, duration.data(), duration.size() * sizeof(float));
    read_exact(fixture, character.data(), character.size() * sizeof(std::int64_t));
    read_exact(fixture, previous.data(), previous.size() * sizeof(std::int64_t));
    read_exact(fixture, next.data(), next.size() * sizeof(std::int64_t));
    read_exact(fixture, phase.data(), phase.size() * sizeof(std::int64_t));
    if (fixture.peek() != EOF) throw std::runtime_error("unexpected bytes after fixture");

    const auto load_start = Clock::now();
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "handwrittenGen-benchmark");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    Ort::Session session(env, argv[1], options);
    const double load_ms = elapsed_ms(load_start);

    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const std::array<int64_t, 3> shape3{1, points, 3};
    const std::array<int64_t, 2> shape2{1, points};
    const std::array<int64_t, 1> shape1{1};
    std::vector<float> z(z0.size()), sc(sc0.size());
    std::int64_t step = 0;
    auto float3 = [&](std::vector<float>& values) {
        return Ort::Value::CreateTensor<float>(memory, values.data(), values.size(), shape3.data(), shape3.size());
    };
    auto float2 = [&](std::vector<float>& values) {
        return Ort::Value::CreateTensor<float>(memory, values.data(), values.size(), shape2.data(), shape2.size());
    };
    auto int2 = [&](std::vector<std::int64_t>& values) {
        return Ort::Value::CreateTensor<std::int64_t>(memory, values.data(), values.size(), shape2.data(), shape2.size());
    };
    const char* names[] = {"z", "sc", "step", "char", "prev", "next", "phase", "progress", "duration"};
    const char* outputs[] = {"next_z", "next_sc"};
    Ort::RunOptions run_options;
    std::vector<double> timings;
    timings.reserve(runs);

    for (int run = 0; run < runs + 2; ++run) {
        std::copy(z0.begin(), z0.end(), z.begin());
        std::copy(sc0.begin(), sc0.end(), sc.begin());
        const auto begin = Clock::now();
        for (step = 0; step < 8; ++step) {
            Ort::Value inputs[] = {
                float3(z), float3(sc),
                Ort::Value::CreateTensor<std::int64_t>(memory, &step, 1, shape1.data(), shape1.size()),
                int2(character), int2(previous), int2(next), int2(phase), float2(progress), float2(duration)
            };
            auto result = session.Run(run_options, names, inputs, 9, outputs, 2);
            const float* next_z = result[0].GetTensorData<float>();
            const float* next_sc = result[1].GetTensorData<float>();
            std::copy(next_z, next_z + z.size(), z.begin());
            std::copy(next_sc, next_sc + sc.size(), sc.begin());
        }
        const double total = elapsed_ms(begin);
        for (float value : sc) if (!std::isfinite(value)) throw std::runtime_error("non-finite output");
        if (run >= 2) {
            timings.push_back(total);
            std::printf("run=%d ms=%.2f\n", run - 1, total);
        }
    }
    const double sum = std::accumulate(timings.begin(), timings.end(), 0.0);
    std::printf("ort=%s points=%d threads=%d load_ms=%.2f runs=%d median_ms=%.2f mean_ms=%.2f min_ms=%.2f max_ms=%.2f\n",
                OrtGetApiBase()->GetVersionString(), points, threads, load_ms, runs, median(timings), sum / timings.size(),
                *std::min_element(timings.begin(), timings.end()), *std::max_element(timings.begin(), timings.end()));
    std::ofstream result("result.bin", std::ios::binary);
    result.write(reinterpret_cast<const char*>(sc.data()), sc.size() * sizeof(float));
    result.close();
    if (!result) throw std::runtime_error("cannot write result.bin");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "handwrittenGen benchmark: %s\n", error.what());
    return 1;
}
