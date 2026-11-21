// Reference logits of llama.cpp (PR 32517) for Hy4-flash (docs/HY4_PLAN.md):
//   hy4_ref MODEL IDS_FILE OUT_PREFIX NGEN [1: the prompt one token at a time]
// Build against the PR's CPU build (L = its tree):
//   g++ -O2 -std=c++17 -Wno-deprecated-declarations -I$L/include -I$L/ggml/include scripts/hy4_ref.cpp \
//       -L$L/build-cpu/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build-cpu/bin -o hy4_ref
// IDS_FILE: whitespace-separated token ids. Writes OUT_PREFIX.logits (n x vocab float32, every
// prompt position) and OUT_PREFIX.gen (the greedy ids, one a line), each new token's logits too.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fstream>
#include <string>
int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage\n"); return 1; }
    std::vector<llama_token> ids;
    { std::ifstream f(argv[2]); long v; while (f >> v) ids.push_back((llama_token) v); }
    int ngen = atoi(argv[4]);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = 8192; cp.n_batch = 8192; cp.n_ubatch = 512;     // (a prompt is one batch)
    cp.n_threads = 48; cp.n_threads_batch = 48;
    llama_context * ctx = llama_init_from_model(model, cp);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const bool single = argc > 5 && atoi(argv[5]) == 1;   // the prompt one token at a time
    FILE * fl = fopen((std::string(argv[3]) + ".logits").c_str(), "wb");
    const float * last = nullptr;
    if (single) {
        llama_batch b1 = llama_batch_init(1, 0, 1);
        for (size_t i = 0; i < ids.size(); ++i) {
            b1.token[0] = ids[i]; b1.pos[0] = (llama_pos) i; b1.n_seq_id[0] = 1; b1.seq_id[0][0] = 0; b1.logits[0] = 1;
            b1.n_tokens = 1;
            if (llama_decode(ctx, b1)) { fprintf(stderr, "decode failed\n"); return 3; }
            last = llama_get_logits_ith(ctx, 0);
            fwrite(last, 4, nv, fl);
        }
    } else {
        llama_batch b = llama_batch_init((int) ids.size(), 0, 1);
        for (size_t i = 0; i < ids.size(); ++i) {
            b.token[i] = ids[i]; b.pos[i] = (llama_pos) i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
        }
        b.n_tokens = (int) ids.size();
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 3; }
        for (size_t i = 0; i < ids.size(); ++i) fwrite(llama_get_logits_ith(ctx, (int) i), 4, nv, fl);
        last = llama_get_logits_ith(ctx, (int) ids.size() - 1);
    }
    FILE * fg = fopen((std::string(argv[3]) + ".gen").c_str(), "w");
    llama_pos pos = (llama_pos) ids.size();
    llama_batch one = llama_batch_init(1, 0, 1);
    for (int g = 0; g < ngen; ++g) {
        int best = 0; for (int j = 1; j < nv; ++j) if (last[j] > last[best]) best = j;
        fprintf(fg, "%d\n", best); fflush(fg);
        one.token[0] = best; one.pos[0] = pos++; one.n_seq_id[0] = 1; one.seq_id[0][0] = 0; one.logits[0] = 1; one.n_tokens = 1;
        if (llama_decode(ctx, one)) { fprintf(stderr, "decode failed\n"); return 4; }
        last = llama_get_logits_ith(ctx, 0);
        fwrite(last, 4, nv, fl);
    }
    fclose(fl); fclose(fg);
    llama_free(ctx); llama_model_free(model);
    return 0;
}
