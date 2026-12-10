// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "subscriber.h"
#include "subscription.h"
#include <deque>
#include <memory>
#include <thread>
#include <unordered_set>

namespace vllm::peer_l1 {
class Relay {
  enum {
    Frames,
    Bytes,
    Readers,
    Attaches,
    Overflows,
    Invalidations,
    Heartbeats,
    Count
  };
  FeedStats<Count> stats_;
  struct Slot : Cursor {
    OwnerSubscription upstream;
    uint64_t updates = 0;
    Frame frame{};
    std::unordered_set<uint64_t> prefixes;
    bool apply(const Frame& update, const std::vector<Event>& events) {
      if (update.snapshot) prefixes.clear();
      for (const auto& event : events) {
        if (event.present) {
          prefixes.insert(event.peer_key_prefix);
          if (prefixes.size() > limit) return false;
        } else {
          prefixes.erase(event.peer_key_prefix);
        }
      }
      frame = update;
      return true;
    }
  };
  using Packet = std::shared_ptr<const std::vector<char>>;
  struct Reader : SubscriberSocket {
    std::deque<Packet> queue;
    size_t offset = 0, unsent = 0;
    FeedStats<Count>* stats = nullptr;
    ~Reader() {
      if (stats) --stats->values[Readers];
    }
    bool pending() const { return !queue.empty(); }
    void enqueue(Packet packet) {
      if (!pending()) progress = Clock::now();
      unsent += packet->size();
      queue.push_back(std::move(packet));
    }
    bool flush(int fd) {
      size_t budget = kIoBudgetBytes;
      while (pending() && budget) {
        auto& packet = *queue.front();
        auto before = offset;
        bool ok = send(fd, packet.data(), packet.size(), offset, budget);
        stats->values[Bytes] += offset - before;
        if (!ok) return false;
        unsent -= offset - before;
        if (offset < packet.size()) break;
        Envelope envelope;
        memcpy(&envelope, packet.data(), sizeof(envelope));
        ++stats->values[envelope.kind == FeedRecord::Frame ? Frames
                        : envelope.kind == FeedRecord::Heartbeat
                            ? Heartbeats
                            : Invalidations];
        offset = 0;
        queue.pop_front();
      }
      return true;
    }
  };
  uint64_t session_;
  size_t backlog_;
  Credential credential_;
  std::vector<Slot> slots_;
  int listener_;
  std::atomic<bool> stop_{false};
  ThreadError error_;
  std::thread thread_;

  static size_t packet_size(const Frame* frame) {
    return sizeof(Envelope) +
           (frame ? sizeof(Frame) + frame->n * sizeof(Event) : 0);
  }
  Packet packet(uint32_t id, const Frame* frame, const Event* events,
                FeedRecord empty = FeedRecord::Invalidate,
                uint64_t received_us = 0) const {
    Envelope envelope{};
    envelope.received_us = received_us;
    envelope.session = session_;
    envelope.slot = id;
    envelope.kind = frame ? FeedRecord::Frame : empty;
    auto data = std::make_shared<std::vector<char>>(packet_size(frame));
    memcpy(data->data(), &envelope, sizeof(envelope));
    if (frame) {
      auto* body = data->data() + sizeof(envelope);
      memcpy(body, frame, sizeof(Frame));
      if (frame->n)
        memcpy(body + sizeof(Frame), events, frame->n * sizeof(Event));
    }
    return data;
  }
  bool attach(Reader& reader, std::vector<Packet>& snapshots) {
    if (reader.request.epoch != session_ || reader.request.reader) return false;
    if (snapshots.empty()) snapshots.resize(slots_.size());
    for (size_t id = 0; id < slots_.size(); ++id) {
      auto& slot = slots_[id];
      if (!slot.sequence) continue;
      Frame frame = slot.frame;
      frame.snapshot = 1;
      frame.n = slot.prefixes.size();
      if (packet_size(&frame) > backlog_ - reader.unsent) {
        ++stats_.values[Overflows];
        return false;
      }
      if (!snapshots[id]) {
        std::vector<Event> entries;
        entries.reserve(frame.n);
        for (auto prefix : slot.prefixes)
          entries.push_back({frame.sequence, prefix, 1});
        snapshots[id] = packet(id, &frame, entries.data());
      }
      reader.enqueue(snapshots[id]);
    }
    reader.stats = &stats_;
    ++stats_.values[Readers];
    ++stats_.values[Attaches];
    return true;
  }
  void broadcast(Subscribers<Reader>& readers, uint32_t id, const Frame* frame,
                 const Event* events, uint64_t received_us = 0) {
    Packet shared;
    size_t bytes = packet_size(frame);
    for (auto it = readers.begin(); it != readers.end();) {
      auto& reader = it->second;
      if (reader.stats) {
        if (bytes > backlog_ - reader.unsent) {
          ++stats_.values[Overflows];
          close(it->first);
          it = readers.erase(it);
          continue;
        }
        if (!shared)
          shared =
              packet(id, frame, events, FeedRecord::Invalidate, received_us);
        reader.enqueue(shared);
      }
      ++it;
    }
  }
  void run() noexcept {
    try {
      Subscribers<Reader> readers;
      auto heartbeat = packet(0, nullptr, nullptr, FeedRecord::Heartbeat);
      while (!stop_.load()) {
        std::vector<pollfd> ready;
        readers.descriptors(listener_, ready);
        auto upstream = ready.size();
        for (auto& slot : slots_)
          ready.push_back(slot.upstream.socket.descriptor());
        if (poll(ready.data(), ready.size(), kPollIntervalMs) < 0) {
          if (errno == EINTR) continue;
          throw std::system_error(errno, std::generic_category(),
                                  "Peer L1 relay poll");
        }
        std::vector<Packet> snapshots;
        readers.service(
            ready, upstream, credential_, [&](int fd, Reader& reader) {
              if (!reader.stats && !attach(reader, snapshots)) return false;
              if (!reader.pending() && Clock::now() - reader.progress >=
                                           std::chrono::milliseconds(250)) {
                if (heartbeat->size() > backlog_) {
                  ++stats_.values[Overflows];
                  return false;
                }
                reader.enqueue(heartbeat);
              }
              return reader.flush(fd);
            });
        for (size_t id = 0; id < slots_.size(); ++id) {
          auto& slot = slots_[id];
          slot.upstream.service(
              ready[upstream + id].revents, slot, false,
              [&](const Frame& frame, const auto& events) {
                auto received_us =
                    slot.updates++ % 64 == 0 ? wall_time_us() : 0;
                if (!slot.apply(frame, events)) return false;
                broadcast(readers, id, &frame, events.data(), received_us);
                return true;
              },
              [&] {
                if (slot.sequence) broadcast(readers, id, nullptr, nullptr);
                slot.sequence.reset();
                slot.prefixes.clear();
              });
        }
      }
    } catch (...) {
      error_.capture();
    }
    close(listener_);
  }

 public:
  Relay(const char* endpoint, const char* const* owners, const uint64_t* epochs,
        const uint64_t* limits, size_t n, const Credential* credential,
        size_t backlog)
      : backlog_(backlog), credential_(*credential), slots_(n) {
    do {
      if (getentropy(&session_, sizeof(session_)))
        throw std::system_error(errno, std::generic_category(),
                                "Peer L1 feed session");
    } while (!session_);
    for (size_t i = 0; i < n; ++i) {
      slots_[i].epoch = epochs[i];
      slots_[i].limit = limits[i];
      slots_[i].upstream.socket.configure(subscription_endpoint(owners[i]),
                                          epochs[i], credential);
    }
    listener_ = make_listener(address(endpoint));
    try {
      thread_ = std::thread([this] { run(); });
    } catch (...) {
      close(listener_);
      throw;
    }
  }
  void stats(uint64_t* out) const { stats_.snapshot(out); }
  uint64_t session() const { return session_; }
  void check_error() const { error_.check(); }
  void stop() {
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
  }
  ~Relay() { stop(); }
};
}  // namespace vllm::peer_l1
