#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
namespace mdit::models::qwen21 {
using Progress = std::function<void(int)>;
struct Job {
  std::string te, dit, vae;
  std::vector<int> ids;
  int cut, width, height, steps, device;
  struct Reference {
    int slot, width, height;
    const uint8_t *rgb;
  };
  std::vector<Reference> refs;
  std::vector<std::string> loras;
  std::vector<float> strengths;
  const uint8_t *mask, *base;
  uint64_t seed;
  uint8_t *out;
};
// Bound to one loaded recipe. Never shared across model or adapter switches.
class Session {
public:
  Session(int device, bool resident);
  ~Session();
  void run(const Job &, const Progress &);
private:
  struct Impl;
  std::unique_ptr<Impl> state_;
};
std::unique_ptr<Session> make_session(int32_t device, bool resident);
} // namespace mdit::models::qwen21
