#pragma once
#include "speculate.h"
#include "tokenizer.h"
namespace q4 {
void agentic_benchmark(Model &, const Tokenizer &, int drafts, int length, int rounds);
}
