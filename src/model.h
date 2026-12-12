#pragma once
#include "ple.h"
#include "state.h"
namespace q4 {
enum class Pass { Trunk, Verify, Draft, Teacher, Align, Diffuse, Prefill, Chain };
class Model {
  public:
    Model(const Gguf &, const Gguf *adapter, int capacity, bool optimized_head = false,
          const Gguf *companion = nullptr);
    ~Model();
    Model(const Model &) = delete;
    static constexpr bool fits_batch(size_t history, size_t width, size_t limit) {
        return width > 0 && width <= 16 && history <= limit && width <= limit - history;
    }
    // Trunk verification consumes one to sixteen tokens and returns each prediction.
    std::vector<std::vector<float>> forward(std::span<const int> input, Pass pass = Pass::Trunk);
    std::vector<int> predict(std::span<const int>, Pass pass = Pass::Trunk);
    void accept_prefix(int count, int keep, const std::vector<float> &logits);
    // For a verification block, return committed input count and correction/bonus ID.
    int draw(int top_k, std::span<const double> params);

    std::pair<int, int> decide(std::span<const int>, bool verify, int top_k, std::span<const double> params);
    bool profile = false;
    std::map<std::string, double> timings_ms;
    bool use_flash = false;
    const std::vector<float> &current_logits();
    int flash_block = 0, mask_token = -1;
    std::vector<int> chain(int anchor, int count, std::span<const int> forced = {});
    std::vector<int> diffuse(int anchor, int drafts);
    void update_shortlist(std::span<const int>, bool new_request = false);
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
        float *conv_trail = nullptr, *ple_trail = nullptr;
        DeltaJournal journal;
        AttState att{};
    };
    std::vector<int> tap_layers, windows;
    std::vector<FlashKV> flash_cache;
    float *flash_scores = nullptr;
    int fheads = 0, fkv = 0, fdim = 0, frot = 0, fff = 0, ftaps = 0, fgroup = 0, fselect = 0, frank = 0;
    float feps = 0, fbase = 0;
    int *sel_runs = nullptr, *sel_ids = nullptr;
    Lattice lattice;
    void correct_lattice(const float *, int, const float *);
    void setup_flash(const Gguf &);
    float *flash_query_key(const std::string &, const float *, int);
    struct Scores {
        float *data;
        int rows;
        const int *map;
    };
    Scores readout(Pass, const float *);
    void copy_logits(Stream, Scores, int);
    void encode_flash(float *);
    void build_diffusion(int, bool);
    Matrix shortlist{};
    int *short_ids = nullptr;
    int shortlist_base = 0;
    std::vector<int> shortlist_tokens;
    int2 *row_updates = nullptr;
    std::vector<std::vector<int2>> pending_updates;
    void pack_rows(std::vector<int2>);
    const Gguf &gg;
    std::map<std::string, Matrix> weights;
    std::map<std::string, std::pair<float *, size_t>> vectors;
    std::vector<std::unique_ptr<Device>> allocations;
    template <class T = float> T *allocate(size_t count) {
        return static_cast<T *>(allocations.emplace_back(std::make_unique<Device>(count * sizeof(T)))->p);
    }
    void load_weights(const Gguf &, bool flash = false);
    std::unique_ptr<Ple> ple;
    std::vector<Layer> layers;
    struct Runtime;
    std::unique_ptr<Runtime> rt;
    int d, h, rank, trunk_count, experts, k, ff, sd, kh, vh, kernel, ple_kernel;
    Attention att;
    float alpha = 0;
    int graph_context = 0;
    size_t used = 0, available = 0;
    bool compare_ids = false;
    int sample_count = 0;
    int *sort_a = nullptr, *sort_b = nullptr;
    double *cdf = nullptr, *mass = nullptr;
    void prepare_sampling(int, std::span<const double>);
    void sample_scores(Stream, const float *);
    int *sampling_runs = nullptr, *sampling_ids = nullptr;
    double *sampling_params = nullptr;
    float *last_logits, *saved_draft;
    float *workspace, *hidden, *draft_hidden, *wide_outputs, *previous_hidden, *predictions;
    int *forced_ids, *ids, *positions, *winners, *arg_scratch;
    std::vector<std::vector<float>> run(std::span<const int>, Pass, std::vector<int> *);
    uint64_t *row_ids;
    float *buffer(size_t);
    const float *vec(const std::string &, size_t);
    float *linear(const std::string &, const float *, int, int, int groups = 1, const int *selected = nullptr,
                  bool grouped = false, bool reuse = false);
    std::pair<float *, float *> paired(const std::string &, const std::string &, const std::string &,
                                       const std::string &, const float *, int, int, int);
    std::pair<float *, float *> hc(const std::string &, float *, bool);
    float *moe(const std::string &, const float *);
    void layer(int, float *, int);
    void build(int, Pass, bool compact);
};
} // namespace q4
