// q4lite STRATA_Q4_PACK_PARTIAL (q4_model.cu build_packed_s8): parsed with the shared individual-switch helper
// strata::core::q4_arch_env_on: "1" is on, "0" or unset is off.  The first revision compared the raw control byte
// (pp[0] == 1) so STRATA_Q4_PACK_PARTIAL=1 read as off and the partial pack never ran.  No GPU.
#include <cstdio>
#include <cstdlib>

#include "strata/core/q4_arch_switch.hpp"

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

int main() {
    // off by default: unset keeps build_packed_s8 all-or-nothing
    set_env("STRATA_Q4_PACK_PARTIAL", nullptr);
    CHECK(!strata::core::q4_arch_env_on("STRATA_Q4_PACK_PARTIAL"));
    // set to off
    set_env("STRATA_Q4_PACK_PARTIAL", "0");
    CHECK(!strata::core::q4_arch_env_on("STRATA_Q4_PACK_PARTIAL"));
    set_env("STRATA_Q4_PACK_PARTIAL", "");
    CHECK(!strata::core::q4_arch_env_on("STRATA_Q4_PACK_PARTIAL"));
    // "1" is on — the regression: the old control-byte compare read this as off
    set_env("STRATA_Q4_PACK_PARTIAL", "1");
    CHECK(strata::core::q4_arch_env_on("STRATA_Q4_PACK_PARTIAL"));
    // an individual switch: any value that does not start with "0" is on, and the STRATA_Q4_ARCH master does not turn it on
    set_env("STRATA_Q4_PACK_PARTIAL", "true");
    CHECK(strata::core::q4_arch_env_on("STRATA_Q4_PACK_PARTIAL"));
    set_env("STRATA_Q4_PACK_PARTIAL", nullptr);
    set_env("STRATA_Q4_ARCH", "1");
    CHECK(!strata::core::q4_arch_env_on("STRATA_Q4_PACK_PARTIAL"));
    set_env("STRATA_Q4_ARCH", nullptr);
    if (failed) { std::fprintf(stderr, "q4_pack_partial_flag_test: %d failed\n", failed); return 1; }
    std::printf("q4_pack_partial_flag_test: ok\n");
    return 0;
}
