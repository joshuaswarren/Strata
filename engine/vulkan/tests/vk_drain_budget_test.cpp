// engine/vulkan/tests/vk_drain_budget_test.cpp - DrainBudget semantics with a
// fake clock: a refusal starts one shared window, progress clears it, and a
// persistent refusal expires after the window - the contract the recursive
// alloc() retry tree depends on (wB4 review). Pure CPU, no device needed.
#include "../src/vk_rt.h"

#include <cstdio>

using Clock = std::chrono::steady_clock;

int main() {
    Clock::time_point fake{};
    auto make = [&] {
        vk::DrainBudget db;
        db.window = std::chrono::seconds(120);
        db.now = [&] { return fake; };
        return db;
    };
    auto fail = [](const char* what) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        return 1;
    };

    // Persistent refusal: window opens on first refusal, expires at +120 s.
    {
        auto db = make();
        if (db.waiting() || db.expired()) return fail("fresh budget must not wait or expire");
        db.refuse();
        if (!db.waiting()) return fail("refuse() must open the window");
        fake += std::chrono::seconds(119);
        if (db.expired()) return fail("window must still be open at 119 s");
        fake += std::chrono::seconds(2);
        if (!db.expired()) return fail("window must expire past 120 s");
    }

    // One budget, many refusals: the first refusal owns the window (no fresh
    // deadline per retry level).
    {
        auto db = make();
        db.refuse();
        fake += std::chrono::seconds(100);
        db.refuse();  // a nested retry refusing 100 s later must not extend
        fake += std::chrono::seconds(25);
        if (!db.expired()) return fail("later refusals must share, not extend, the window");
    }

    // Progress resets: a successful alloc clears the budget, and the next
    // refusal gets a fresh window from *that* refusal.
    {
        auto db = make();
        db.refuse();
        fake += std::chrono::seconds(60);
        db.progress();
        if (db.waiting()) return fail("progress() must clear the window");
        db.refuse();
        fake += std::chrono::seconds(60);  // total 180 s since t0, 60 since reuse
        if (db.expired()) return fail("window must restart from the new refusal");
        fake += std::chrono::seconds(61);
        if (!db.expired()) return fail("second window must expire on its own schedule");
    }

    std::fprintf(stderr, "ok\n");
    return 0;
}
