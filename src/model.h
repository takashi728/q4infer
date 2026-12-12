#pragma once
#include "ple.h"
#include "state.h"
namespace q4 {
enum class Pass { Trunk, Verify, Draft, Teacher, Align };
class Model {
  public:
    Model(const Gguf &, const Gguf *adapter, int capacity);
    ~Model();
    Model(const Model &) = delete;
    // Trunk verification consumes one to seven tokens and returns each prediction.
    std::vector<std::vector<float>> forward(std::span<const int> input, Pass pass = Pass::Trunk);
    void accept_prefix(int count, int keep, const std::vector<float> &logits);
    void seed_draft(int trunk_slot = -1);
    void reset() {
        trunk.reset();
        draft.reset();
    }
    int capacity, vocab;
    State trunk, draft;

  private:
    struct Layer {
        bool recurrent = false, has_ple = false;
        int pool = 0;
        float *conv = nullptr, *delta = nullptr, *ple = nullptr;
        float *conv_trail = nullptr, *delta_trail = nullptr, *ple_trail = nullptr;
        AttState att{};
    };
    const Gguf &gg;
    std::map<std::string, Matrix> weights;
    std::map<std::string, std::pair<float *, size_t>> vectors;
    std::vector<std::unique_ptr<Device>> allocations;
    std::unique_ptr<Ple> ple;
    std::vector<Layer> layers;
    struct Runtime;
    std::unique_ptr<Runtime> rt;
    int d, h, rank, trunk_count, experts, k, ff, sd, kh, vh, kernel, ple_kernel;
    Attention att;
    float alpha = 0;
    size_t used = 0, available = 0;
    float *workspace, *hidden, *draft_hidden, *wide_outputs, *previous_hidden, *predictions;
    int *ids, *positions;
    uint64_t *row_ids;
    float *buffer(size_t);
    const float *vec(const std::string &, size_t);
    float *linear(const std::string &, const float *, int, int, int groups = 1, const int *selected = nullptr,
                  bool grouped = false);
    std::pair<float *, float *> paired(const std::string &, const std::string &, const std::string &,
                                       const std::string &, const float *, int, int, int);
    std::pair<float *, float *> hc(const std::string &, float *, bool);
    float *moe(const std::string &, const float *);
    void layer(int, float *, int);
    void build(int, Pass);
};
} // namespace q4
