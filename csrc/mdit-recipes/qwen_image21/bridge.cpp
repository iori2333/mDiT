#include "mdit/src/ffi/qwen21.rs.h"
#include "models/qwen21/session.hpp"
#include <stdexcept>
namespace mdit::models::qwen21 {
void infer(Session &session, const Params &p, rust::Slice<const uint8_t> rgb,
           rust::Slice<uint8_t> out, Sink &sink) {
  Job j{};
  j.width = p.width;
  j.height = p.height;
  j.device = p.device;
  j.steps = p.steps;
  j.seed = p.seed;
  j.te = std::string(p.te);
  j.dit = std::string(p.dit);
  j.vae = std::string(p.vae);
  j.ids.assign(p.ids.begin(), p.ids.end());
  j.cut = p.cut;
  j.out = out.data();
  const auto area = size_t(p.width) * p.height;
  if (out.size() != area * 3 || p.slots.size() != p.widths.size() ||
      p.slots.size() != p.heights.size() ||
      p.strengths.size() != p.lora_paths.size())
    throw std::invalid_argument("Invalid Qwen job");
  if (!p.mask.empty()) {
    if (p.mask.size() != area || p.base.size() != area * 3)
      throw std::invalid_argument("Invalid mask dimensions");
    j.mask = p.mask.data();
    j.base = p.base.data();
  }
  size_t offset = 0;
  for (size_t i = 0; i < p.slots.size(); i++) {
    size_t bytes = size_t(p.widths[i]) * p.heights[i] * 3;
    if (bytes > rgb.size() - offset)
      throw std::invalid_argument("Invalid reference bytes");
    j.refs.push_back(
        {p.slots[i], p.widths[i], p.heights[i], rgb.data() + offset});
    offset += bytes;
  }
  for (auto &path : p.lora_paths)
    j.loras.emplace_back(std::string(path));
  j.strengths.assign(p.strengths.begin(), p.strengths.end());
  session.run(j, [&](int n) {
    if (!tick(sink, n))
      throw std::runtime_error("MDIT_CANCELLED: Qwen21");
  });
}
} // namespace mdit::models::qwen21
