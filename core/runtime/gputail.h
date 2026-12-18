/* gputail.h -- off-rank GPU expert tail backend (Tier::PeerVRAM) behind ExpertTail.
 *
 * Executes routed MoE experts residing on Tier::PeerVRAM (allocated and loaded by Mover +
 * Engine::load_weights) on an off-rank GPU strictly through the existing Registry kernel plugin
 * ABI. Dynamic promotions/demotions between Tier::PeerVRAM and rank Tier::VRAM are observed live
 * via the rank's weight tables without invalidating recorded passes.
 */
#pragma once
#include "runtime/tail.h"

#include <memory>

namespace rad {

class Mover;
class Registry;
struct Plan;
struct Program;
struct ResolvedPluginOptions;

struct GpuTailConfig {
    int            rank = 0;
    int            world_size = 1;
    int            owner = 0;
    std::string    model_name;
    int            rank_device = -1;
    int            tail_device = -1;
    RadStream      rank_stream = nullptr;
    const Program* program = nullptr;
    const Plan*    plan = nullptr;
    const Mover*   mover = nullptr;
    Registry*      base_registry = nullptr;
    std::shared_ptr<const ResolvedPluginOptions> plugin_options;
    bool           check = false;   /* RADIANCE_GPU_TAIL_CHECK=1 self-verification */
};

/* Construct and open a GpuTail backend for one rank, or return null if no eligible layer has
 * Tier::PeerVRAM experts or the peer device cannot initialize. */
std::unique_ptr<ExpertTail> make_gpu_tail(const GpuTailConfig& cfg);

}  /* namespace rad */
