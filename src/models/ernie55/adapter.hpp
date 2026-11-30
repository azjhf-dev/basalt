// src/models/ernie55/adapter.hpp - the ERNIE 5.5 Flash Preview adapter.
#pragma once
#include "basalt/model/adapter.hpp"

#include <cstddef>
#include <vector>

namespace basalt::models::ernie55 {
std::unique_ptr<model::ModelAdapter> make_adapter();
/// The ernie5 pre-tokenizer: byte offsets of the piece ends of text[0, size). See tokenizer/pretok_ernie5.cpp.
void pretok_ernie5(const char* text, size_t size, std::vector<size_t>& ends);
}
