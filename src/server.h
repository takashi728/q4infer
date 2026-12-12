#pragma once
#include "speculate.h"
#include "tokenizer.h"
namespace q4 {
void serve(Model &, const Tokenizer &, std::string address, int port, int drafts, bool lookup);
}
