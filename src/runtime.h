#pragma once
#include "model.h"
#include <array>
namespace q4 {
struct Model::Runtime {
    Stream s;
    struct RestoreStream {
        Stream &stream;
        Stream previous = stream;
        ~RestoreStream() { stream = previous; }
    };
    struct Marker {
        std::string section;
        cudaEvent_t event;
    };
    std::map<int, std::vector<Marker>> marks;
    std::array<double, 19> sampler{};
    std::string group;
    bool tracing = false;
    int capture_key = 0;
    void mark(std::string section) {
        if (!tracing || (!group.empty() && section != group && section != "end"))
            return;
        cudaEvent_t e;
        check(cudaEventCreate(&e));
        marks[capture_key].push_back({std::move(section), e});
        check(cudaEventRecordWithFlags(e, s, cudaEventRecordExternal));
    }
    void collect(int key, std::map<std::string, double> &totals) {
        auto &events = marks.at(key);
        for (size_t i = 1; i < events.size(); i++) {
            float ms;
            check(cudaEventElapsedTime(&ms, events[i - 1].event, events[i].event));
            totals[events[i - 1].section] += ms;
        }
    }
    std::map<int, cudaGraphExec_t> graphs;
    std::map<int, const float *> verify_rows;
    Runtime() { check(cudaStreamCreateWithFlags(&s.handle, cudaStreamDefault)); }
    ~Runtime() {
        for (auto [k, g] : graphs)
            cudaGraphExecDestroy(g);
        for (auto &[k, events] : marks)
            for (auto &m : events)
                cudaEventDestroy(m.event);
        cudaStreamDestroy(s);
    }
};
} // namespace q4
