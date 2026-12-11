// src/program/serve/commands.cpp - scheduling and protocol command dispatch.
#include "state.hpp"
#include "../cli/tokens.hpp"

namespace basalt::program::serve {

namespace {
// the busy clock runs while a request or a batch window does
struct BusyClock {
    double& total;
    bool& on;
    Clock::time_point t0;
    BusyClock(double& total_, bool& on_, Clock::time_point& from) : total(total_), on(on_), t0(Clock::now()) {
        from = t0;
        on = true;
    }
    ~BusyClock() {
        total += std::chrono::duration<double>(Clock::now() - t0).count();
        on = false;
    }
};
}  // namespace

uint64_t fnv1a(const void* data, size_t n, uint64_t h) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

std::vector<ImgKey> Runtime::imgs_below(const std::vector<ImgKey>& all, int64_t L) {
    std::vector<ImgKey> v;
    for (const ImgKey& k : all) if (k.start < L) v.push_back(k);
    return v;
}

bool Runtime::batch_on() { for (const BSlot& b : bs) if (b.active) return true; return false; }

void Runtime::stats_tick(bool force) {
    if (!stats.due(Clock::now(), force)) return;
    std::string out = stats.slot_lines();
    int64_t total = 0;
    std::vector<uint8_t> homes;
    std::vector<uint32_t> routed;
    if (expert_map(total, homes, routed)) out += ConsoleStats::map_line(total, homes, routed);
    std::string cards;
    for (const CardFacts& c : card_facts()) {
        char bus[32] = {}, gbps[32] = "-";
        if (cudaDeviceGetPCIBusId(bus, sizeof bus, c.device) != cudaSuccess) continue;
        if (c.h2d_gbps > 0) std::snprintf(gbps, sizeof gbps, "%.1f", c.h2d_gbps);
        cards += (cards.empty() ? "" : ";") + std::string(bus) + "/" + std::to_string(c.expert_slots) + "/" + gbps + "/" +
                 std::to_string(c.expert_bytes >> 20) + "/" + (c.kv_bytes >= 0 ? std::to_string(c.kv_bytes >> 20) : "-");
    }
    if (!cards.empty() && cards != cards_sent_) {
        cards_sent_ = cards;
        out += "INFO cards=" + cards + "\n";
    }
    if (out.empty()) return;
    std::fputs(out.c_str(), stdout);
    std::fflush(stdout);
}

Flow Runtime::dispatch() {
    if (batch_on()) {
        if (!try_next_line(line)) {
            const BusyClock busy(busy_s, busy_on, busy_from);
            const size_t active = (size_t) std::count_if(bs.begin(), bs.end(), [](const BSlot& b) { return b.active; });
            if (!next_batch_window()) return Flow::error;
            // a slot that ended its request has its last figures out with its BDONE
            stats_tick(active != (size_t) std::count_if(bs.begin(), bs.end(), [](const BSlot& b) { return b.active; }));
            return Flow::next;
        }
    } else {
        kv_ceiling_note();   // between requests too: the free VRAM also moves without the KV
        // idle: once no line has come for a second (a client's next turn usually comes sooner), what a crash would
        // lose goes to disk, then the idle conversations whose time is up leave VRAM, one at a time while no line
        // waits
        bool got = false, parking = true;
        std::string pe;
        while (!got && (disk.enabled() || parking)) {
            const int r = next_line_within(line, 1000);
            if (r < 0) { basalt::log::info("basalt serve", "input pipe closed"); return Flow::quit; }
            got = r == 1;
            while (!got && !(got = try_next_line(line)) && disk.enabled() && spill_to_disk(false, 1) > 0) {}
            if (got) break;
            parking = parking && park_idle_engine(pe);
            if (!pe.empty()) { std::printf("ERR %s\n", pe.c_str()); return Flow::error; }
            if (!parking) break;
        }
        if (!got && !next_line(line)) { basalt::log::info("basalt serve", "input pipe closed"); return Flow::quit; }
    }
    // --batch: BSTOP <slot> ends that slot at its next batch window; BGEN <slot> <max_new> ... reads the
    // request's prompt and first token as a GEN 1, then continues it in that slot
    if (line.rfind("BSTOP ", 0) == 0) {
        const int b = std::atoi(line.c_str() + 6);
        if (b >= 0 && b < (int) bs.size()) bs[(size_t) b].stop = true;
        return Flow::next;
    }
    if (line.rfind("BYIELD", 0) == 0) return Flow::next;   // for a prompt read that has ended meanwhile
    if (line.rfind("ENC ", 0) == 0 || line.rfind("ENCV ", 0) == 0) {   // the in-engine encoder, between requests and windows
        enc_command(line);
        return Flow::next;
    }
    if (line.rfind("PROBE", 0) == 0) {   // between requests, not a request (basalt-probe's commands)
        std::string perr;
        if (batch_on()) perr = "PROBE: not while batch slots are decoding";
        else probe_command(line, perr);
        if (!perr.empty()) std::printf("ERR %s\n", perr.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    if (line.rfind("VRAM", 0) == 0) {   // between requests, not a request
        std::string verr;
        if (batch_on()) verr = "VRAM: not while batch slots are decoding";
        else vram_command(line, verr, false);
        if (!verr.empty()) std::printf("ERR %s\n", verr.c_str());
        std::fflush(stdout);
        stats_tick(true);   // the cards' expert slots moved
        return Flow::next;
    }
    // LORASCALE <s>, between requests and windows: the loaded LoRA adapter's scale re-armed (docs/lora.md), s 0
    // or more - 0 switches the adapter off, 1 restores the file's own alpha/rank.  Replies LORASCALE <s>.
    if (line.rfind("LORASCALE ", 0) == 0) {
        std::string lerr;
        if (batch_on()) {
            lerr = "LORASCALE: not while batch slots are decoding";
        } else {
            const char* num = line.c_str() + 10;
            char* e = nullptr;
            const double s = std::strtod(num, &e);
            if (e == num || *e != '\0') {
                lerr = "LORASCALE <scale>: a number, 0 or more (0 switches the adapter off)";
            } else if (set_lora_scale((float) s, lerr)) {
                std::printf("LORASCALE %.6g\n", s);
                std::fflush(stdout);
            }
        }
        if (!lerr.empty()) {
            std::printf("ERR %s\n", lerr.c_str());
            std::fflush(stdout);
        }
        return Flow::next;
    }
    // LORASWAP off | LORASWAP <path> [scale], between requests and windows: the LoRA adapter hot-swapped without
    // a model reload (docs/lora.md).  The new file is validated before the running adapter is touched, so a
    // failed swap keeps it; `off` unloads and frees the device copies.  Replies LORASWAP ok / LORASWAP off.
    if (line.rfind("LORASWAP ", 0) == 0) {
        std::string swerr;
        if (batch_on()) {
            swerr = "LORASWAP: not while batch slots are decoding";
        } else {
            const std::string rest = line.substr(9);
            const size_t sp = rest.find(' ');
            const std::string path = rest.substr(0, sp);
            float s = 1.0f;
            if (sp != std::string::npos) {
                const std::string stok = rest.substr(sp + 1);
                char* e = nullptr;
                const double v = std::strtod(stok.c_str(), &e);
                if (e == stok.c_str() || *e != '\0' || v < 0.0)
                    swerr = "LORASWAP <path> [scale]: the scale is a number, 0 or more (paths take no spaces)";
                else
                    s = (float) v;
            }
            if (swerr.empty()) {
                if (path == "off") {
                    if (swap_lora("", 1.0f, swerr)) {
                        std::printf("LORASWAP off\n");
                        std::fflush(stdout);
                    }
                } else if (swap_lora(path, s, swerr)) {
                    std::printf("LORASWAP ok\n");
                    std::fflush(stdout);
                }
            }
        }
        if (!swerr.empty()) {
            std::printf("ERR %s\n", swerr.c_str());
            std::fflush(stdout);
        }
        return Flow::next;
    }
    // LORALOAD <name> <path> [scale], between requests and windows: another adapter resident beside the active
    // one (docs/lora.md's multi-adapter).  Replies LORALOAD ok.
    if (line.rfind("LORALOAD ", 0) == 0) {
        std::string lerr;
        if (batch_on()) {
            lerr = "LORALOAD: not while batch slots are decoding";
        } else {
            const std::string rest = line.substr(9);
            const size_t sp = rest.find(' ');
            const std::string name = rest.substr(0, sp);
            const std::string tail = sp == std::string::npos ? "" : rest.substr(sp + 1);
            const size_t sp2 = tail.find(' ');
            const std::string path = tail.substr(0, sp2);
            float s = 1.0f;
            if (path.empty()) {
                lerr = "LORALOAD <name> <path> [scale]";
            } else if (sp2 != std::string::npos) {
                const std::string stok = tail.substr(sp2 + 1);
                char* e = nullptr;
                const double v = std::strtod(stok.c_str(), &e);
                if (e == stok.c_str() || *e != '\0' || v < 0.0)
                    lerr = "LORALOAD <name> <path> [scale]: the scale is a number, 0 or more (paths take no spaces)";
                else
                    s = (float) v;
            }
            if (lerr.empty() && load_lora(name, path, s, lerr)) {
                std::printf("LORALOAD ok\n");
                std::fflush(stdout);
            }
        }
        if (!lerr.empty()) {
            std::printf("ERR %s\n", lerr.c_str());
            std::fflush(stdout);
        }
        return Flow::next;
    }
    // LORAUSE <name>|off: the adapter forward applies, switched between the resident ones (off: none, the fused
    // paths back).  Replies LORAUSE <name> / LORAUSE off.
    if (line.rfind("LORAUSE ", 0) == 0) {
        std::string uerr;
        if (batch_on()) {
            uerr = "LORAUSE: not while batch slots are decoding";
        } else {
            std::string name = line.substr(8);
            if (name == "off") name.clear();
            if (use_lora(name, uerr)) {
                std::printf("LORAUSE %s\n", name.empty() ? "off" : name.c_str());
                std::fflush(stdout);
            }
        }
        if (!uerr.empty()) {
            std::printf("ERR %s\n", uerr.c_str());
            std::fflush(stdout);
        }
        return Flow::next;
    }
    // LORAUNLOAD <name>: a resident adapter's device copies freed.  Replies LORAUNLOAD ok.
    if (line.rfind("LORAUNLOAD ", 0) == 0) {
        std::string uerr;
        if (batch_on()) {
            uerr = "LORAUNLOAD: not while batch slots are decoding";
        } else if (unload_lora(line.substr(11), uerr)) {
            std::printf("LORAUNLOAD ok\n");
            std::fflush(stdout);
        }
        if (!uerr.empty()) {
            std::printf("ERR %s\n", uerr.c_str());
            std::fflush(stdout);
        }
        return Flow::next;
    }
    // LORALIST: the resident adapters, one "name rank r scale s" each, the active one marked.  Replies LORAS.
    if (line == "LORALIST") {
        const std::string all = list_lora();
        std::printf("LORAS %s\n", all.empty() ? "none" : all.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    // LORABIND <slot> <name>|off|follow: the batch slot's session runs its prompts and windows with the named
    // adapter until rebinding (off: the base model; follow: the active one, the default).  docs/lora.md's
    // per-request selection.  Replies LORABIND ok.
    if (line.rfind("LORABIND ", 0) == 0) {
        std::string berr;
        if (batch_on()) {
            berr = "LORABIND: not while batch slots are decoding";
        } else {
            const std::string rest = line.substr(9);
            const size_t sp = rest.find(' ');
            const std::string slot = rest.substr(0, sp);
            const std::string name = sp == std::string::npos ? "" : rest.substr(sp + 1);
            char* e = nullptr;
            const long b = std::strtol(slot.c_str(), &e, 10);
            if (e == slot.c_str() || *e != '\0' || name.empty()) {
                berr = "LORABIND <slot> <name>|off|follow";
            } else if (b < 0 || b >= (long) bs.size()) {
                berr = "LORABIND: no batch slot " + slot;
            } else if (model::Result r = slot_session((int) b).set_lora_binding(name); !r.ok()) {
                berr = r.message;
            } else {
                std::printf("LORABIND ok\n");
                std::fflush(stdout);
            }
        }
        if (!berr.empty()) {
            std::printf("ERR %s\n", berr.c_str());
            std::fflush(stdout);
        }
        return Flow::next;
    }
    // SLEEP / WAKE, between requests: the expert cache gives its VRAM back down to its smallest size (every
    // expert keeps a RAM copy and the slot it held is remembered), so the process can be suspended with little
    // VRAM left to save; WAKE maps the cache again and puts each expert back in its slot.  Reply: a VRAM line.
    if (line == "SLEEP" || line == "WAKE") {
        std::string verr;
        const bool down = line == "SLEEP";
        if (batch_on()) {
            verr = line + ": not while batch slots are decoding";
        } else {
            sleep_command(down, verr);
        }
        // asleep, the driver holds the engine's GPU state in RAM until the wake: the RAM guard judges no reading
        // then (no shed, no admission wait from it), and judges a fresh one at the wake
        if (down && verr.empty()) basalt::platform::ram_guard_pause(true);
        if (!down) basalt::platform::ram_guard_pause(false);
        if (!verr.empty()) std::printf("ERR %s\n", verr.c_str());
        std::fflush(stdout);
        stats_tick(true);
        return Flow::next;
    }
    if (line == "STATS") {   // the server's console: XSLOT and XMAP lines from now on (console_stats.hpp)
        stats.on = true;
        stats_tick(true);
        return Flow::next;
    }
    if (line.rfind("PMATCH ", 0) == 0 || line.rfind("PFREE ", 0) == 0) {   // a prompt held by handle, between requests and windows
        prompt_command(line);
        return Flow::next;
    }
    if (line.rfind("ERR_GENT ", 0) == 0) {
        std::printf("ERR %s\n", line.c_str() + 9);
        std::fflush(stdout);
        return Flow::next;
    }
    basalt::platform::ram_guard_pause(false);   // a request without a WAKE first: the guard judges again
    admit_slot = -1;
    solo_slot = -1;
    if (line.rfind("SGEN ", 0) == 0 || line.rfind("SGENI ", 0) == 0) {   // SGEN <slot> <max_new> ...: a GEN in that slot
        const bool simg = line.rfind("SGENI ", 0) == 0;
        char* e1 = nullptr;
        const long b = std::strtol(line.c_str() + (simg ? 6 : 5), &e1, 10);
        if (!slot0_solo() || bs.empty() || b < 0 || b >= (long) bs.size() || bs[(size_t) b].active || e1 == line.c_str() + (simg ? 6 : 5)) {
            std::printf("ERR SGEN: no such free slot or slot 0 is not the solo session\n");
            std::fflush(stdout);
            return Flow::next;
        }
        solo_slot = (int) b;
        line = std::string(simg ? "GENI" : "GEN") + e1;
    }
    if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
        const bool bimg = line.rfind("BGENI ", 0) == 0;
        char* e1 = nullptr;
        const long b = std::strtol(line.c_str() + (bimg ? 6 : 5), &e1, 10);
        char* e2 = nullptr;
        const long long mn = std::strtoll(e1, &e2, 10);
        if (bs.empty() || b < 0 || b >= (long) bs.size() || bs[(size_t) b].active || mn < 1 || e2 == e1) {
            std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", o.batch);
            std::fflush(stdout);
            return Flow::next;
        }
        admit_slot = (int) b;
        admit_max_new = mn;
        line = std::string(bimg ? "GENI 1" : "GEN 1") + e2;
    }
    between_requests(line);
    if (line == "QUIT") return Flow::quit;
    // the watchdog watches a request from here until this iteration ends, whichever way it ends
    struct BusyScope {
        BusyScope() { basalt::core::progress().busy.store(true); basalt::core::progress_at("request"); }
        ~BusyScope() { basalt::core::progress().busy.store(false); basalt::core::progress_at("idle"); }
    } busy_scope;
    const BusyClock busy(busy_s, busy_on, busy_from);
    return run_request();
}

}  // namespace basalt::program::serve
