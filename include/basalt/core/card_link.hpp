// include/basalt/core/card_link.hpp - what the cards of a run need to move data between them and from the host: peer
// access for every pair, the host link's measured bandwidth and a card's free memory (architecture/multi-gpu.md).
#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace basalt::core {

/// Opts the ordered pair `from -> to` into CUDA peer access once per process and verifies data integrity over the
/// link (`cudaMemcpyPeer` DMA in both directions plus direct UVA kernel read/write). If un-flushed peer DMA fails
/// (e.g. cross-root-port posted-write bypass) but UVA read/write and `MRd`-flushed peer push both pass, the pair is
/// cached as flush-required and stays disabled for un-flushed callers (`enable_peer_access_pair` / `can_access_peer`
/// return false). If UVA or flushed push fails, peer access is immediately disabled for both directions and cached as
/// unusable. Returns true iff un-flushed verified peer access `from -> to` is active.
bool enable_peer_access_pair(int from, int to);

/// Same as `enable_peer_access_pair`, but also accepts a pair whose un-flushed peer DMA failed while UVA read/write
/// and `MRd`-flushed peer push passed. When returning true, `*needs_flush` is set to true iff callers must invoke
/// `peer_mrd_flush` on the source stream after peer DMA writes before signaling the destination card.
bool enable_peer_access_pair_flushed(int from, int to, bool* needs_flush);

/// True iff ordered pair `from -> to` was verified as requiring `peer_mrd_flush` after peer DMA writes.
bool peer_dma_needs_flush(int from, int to);

/// Issues a single 4-byte volatile device read (`ld.volatile.global.u32`) from `peer_ptr` into `local_sink` on the
/// current device's `stream`, forcing prior posted PCIe `MWr`s targeting the peer device to complete before any
/// subsequent semaphore/event release. Returns false on CUDA launch failure.
bool peer_mrd_flush(const void* peer_ptr, uint32_t* local_sink, void* stream);

/// True iff ordered pair `from -> to` has verified peer access available. Returns false immediately for `from == to`,
/// negative device indices, or when the pair previously failed verification. For an untested
/// pair, enables and verifies it once via `enable_peer_access_pair(from, to)`.
bool can_access_peer(int from, int to);

/// Opts every ordered pair of devices [0, n) into verified peer access, once per process; a pair the driver refuses
/// or that fails the integrity probe is left disabled and its copies go through page-locked host memory. Returns the
/// pairs enabled; `tried` gets the pairs the driver reported as peer-capable.
int enable_peer_access(int n, int& tried);

/// The current device's host->device bandwidth in GB/s from page-locked memory: the fastest burst over up to sixteen
/// rounds of four timed bursts (a disturbance only slows a copy); rounds repeat while the round best keeps moving
/// by more than a tenth, and a plateau counts only after a second of rounds, so a link still stepping up from idle
/// reaches its top speed. -1 when the probe cannot
/// run. `samples`, when given, gets every accepted burst's reading, rounds separated by |.
/// `quiet` drains concurrent host reads before the last round so at least one round has the link to itself.
double probe_h2d_gbps(std::string* samples = nullptr, const std::function<void()>& quiet = {});

/// Bytes free on `device` now; 0 when it cannot be read.
uint64_t card_free_bytes(int device);

}  // namespace basalt::core
