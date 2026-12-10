// Replays samples through the board's own GaitFsm (SAKER_Sender/GaitFsm.h).
// Args: swingEnter pushOffEnter heelStrike [key=value ...]. stdin: "t_ms shankRate thighMag" per line.
// stdout: "phase event" per line (GaitPhase / GaitEvent enum values).
// Optional keys override GaitTiming for offline studies (defaults = the board's):
//   minStanceMs maxPreSwingMs minSwingMs maxSwingMs maxTerminalSwingMs midSwingDropRatio thighMovingDps
//   adaptTs=k  after each heel strike, maxTerminalSwingMs = max(its base value, k * last stride time)
// Build: clang++ -std=c++17 -O2 -I ../../SAKER_Sender fsm_replay.cpp -o fsm_replay
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "GaitFsm.h"
int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: fsm_replay swingEnter pushOffEnter heelStrike [key=value ...]\n"); return 2; }
  GaitFsm fsm;
  fsm.thresholds.swingEnter = atof(argv[1]);
  fsm.thresholds.pushOffEnter = atof(argv[2]);
  fsm.thresholds.heelStrike = atof(argv[3]);
  GaitTiming &g = fsm.timing;
  float adaptTs = 0;
  for (int i = 4; i < argc; i++) {
    const char *eq = strchr(argv[i], '=');
    if (!eq) { fprintf(stderr, "bad arg %s\n", argv[i]); return 2; }
    const size_t n = eq - argv[i];
    const double v = atof(eq + 1);
    if (!strncmp(argv[i], "minStanceMs", n)) g.minStanceMs = v;
    else if (!strncmp(argv[i], "maxPreSwingMs", n)) g.maxPreSwingMs = v;
    else if (!strncmp(argv[i], "minSwingMs", n)) g.minSwingMs = v;
    else if (!strncmp(argv[i], "maxSwingMs", n)) g.maxSwingMs = v;
    else if (!strncmp(argv[i], "maxTerminalSwingMs", n)) g.maxTerminalSwingMs = v;
    else if (!strncmp(argv[i], "midSwingDropRatio", n)) g.midSwingDropRatio = v;
    else if (!strncmp(argv[i], "thighMovingDps", n)) g.thighMovingDps = v;
    else if (!strncmp(argv[i], "adaptTs", n)) adaptTs = v;
    else { fprintf(stderr, "unknown key %s\n", argv[i]); return 2; }
  }
  const uint32_t baseTs = g.maxTerminalSwingMs;
  unsigned t, lastHs = 0;
  float s, m;
  bool first = true;
  while (scanf("%u %f %f", &t, &s, &m) == 3) {
    if (first) { fsm.reset(t); first = false; }
    GaitEvent e = fsm.update(s, m, t);
    if (adaptTs > 0 && e == EVENT_HEEL_STRIKE) {
      const unsigned stride = lastHs ? t - lastHs : 0;
      g.maxTerminalSwingMs = (stride && stride < 3000) ? std::max(baseTs, (uint32_t)(adaptTs * stride)) : baseTs;
      lastHs = t;
    }
    printf("%d %d\n", (int)fsm.phase(), (int)e);
  }
}
