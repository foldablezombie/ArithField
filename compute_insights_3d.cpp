#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#pragma pack(push, 1)
struct Star3D {
  int16_t qx, qy, qz;
  uint8_t fld, dom, cited_log, is_conn, comm, adelic_q;
};
struct AdjHeader { uint32_t magic, n_nodes; uint64_t n_undir; };
struct RawNodeHeader { uint32_t magic, n_nodes; };
struct RawNode {
  uint64_t oa_id; uint32_t cited; float fwci; uint16_t year;
  uint8_t dom, fld; uint16_t sf; uint8_t layer, flags;
};
// 노드당 8B 순수 수식 사이드카 ("INS3", 외부 분야 라벨 fld·FWCI·연도 하드컷 0개!)
// - year      : 출판 연도 (uint16)
// - phi_rate_q: 가교 일률 Φ̇_log = (q/255)*log10(1 + c_u / (1 + Δt)),   [0, 4.0] -> [0, 255]
// - deg_q     : log1p(deg) / log1p(2000) -> [0, 255]
// - nov_g_q   : 기하 도약 Nov_geom = log(d_90 / d_50),                   [0, 5.5] -> [0, 255]
// - phi_acc_q : 가교 가속 Φ̈_log = (q/255)*log10(1 + c_u / (1 + Δt)^2), [0, 3.5] -> [0, 255]
// - flags     : bit0=deg>=5, bit1=geom_jump_hit, bit2=rising_flux,
//               bit3=deg>=15, bit4=deg>=30, bit5=classic_bridge,
//               (bit6=meta_noise, bit7=cited<50은 mark_noise_insights.py가 표기)
struct InsightRec {
  uint16_t year;
  uint8_t phi_rate_q;
  uint8_t deg_q;
  uint8_t nov_g_q;
  uint8_t phi_acc_q;
  uint8_t flags;
  uint8_t pad;
};
#pragma pack(pop)

static inline uint8_t quant_range(float v, float lo, float hi) {
  float t = std::clamp((v - lo) / (hi - lo), 0.0f, 1.0f);
  return uint8_t(std::round(t * 255.0f));
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <data_dir> [output.bin]\n";
    return 2;
  }
  const std::string data = argv[1];
  std::string out_path = argc >= 3 ? argv[2] : (data + "/insights_3d.bin");
  constexpr int REF_YEAR = 2026;

  std::ifstream cf(data + "/coords_3d.bin", std::ios::binary);
  uint32_t cmagic, N; float rad;
  if (!cf || !cf.read(reinterpret_cast<char*>(&cmagic), 4) ||
      !cf.read(reinterpret_cast<char*>(&N), 4) ||
      !cf.read(reinterpret_cast<char*>(&rad), 4)) {
    std::cerr << "Failed to read coords_3d.bin\n"; return 1;
  }
  std::vector<Star3D> stars(N);
  cf.read(reinterpret_cast<char*>(stars.data()), size_t(N) * sizeof(Star3D));
  const float sc = rad / 32767.0f;
  std::vector<float> x(N), y(N), z(N);
  for (uint32_t i = 0; i < N; ++i) {
    x[i] = stars[i].qx * sc; y[i] = stars[i].qy * sc; z[i] = stars[i].qz * sc;
  }

  std::ifstream nf(data + "/nodes.bin", std::ios::binary);
  RawNodeHeader nh{};
  if (!nf || !nf.read(reinterpret_cast<char*>(&nh), sizeof(nh)) || nh.n_nodes != N) {
    std::cerr << "Failed to read nodes.bin\n"; return 1;
  }
  std::vector<RawNode> nodes(N);
  nf.read(reinterpret_cast<char*>(nodes.data()), size_t(N) * sizeof(RawNode));

  std::ifstream af(data + "/adj.bin", std::ios::binary);
  AdjHeader ah{};
  if (!af || !af.read(reinterpret_cast<char*>(&ah), sizeof(ah)) || ah.n_nodes != N) {
    std::cerr << "Failed to read adj.bin\n"; return 1;
  }
  std::vector<uint64_t> off(N + 1);
  std::vector<uint32_t> adj(ah.n_undir * 2);
  af.read(reinterpret_cast<char*>(off.data()), (N + 1) * 8);
  af.read(reinterpret_cast<char*>(adj.data()), ah.n_undir * 2 * 4);

  // 외부 분야 라벨(fld) 행렬·FWCI·연도 하드컷을 모두 제거하고,
  // 3D 좌표 이웃 거리 분위수(d_50, d_90)와 Φ_log의 시간 유속/가속만 계산한다.
  std::vector<float> nov_g(N, 0.0f), phi_rate(N, 0.0f), phi_acc(N, 0.0f);
  int nt = std::max(1, int(std::thread::hardware_concurrency()));
  std::vector<std::thread> pool;
  uint32_t ch = (N + uint32_t(nt) - 1u) / uint32_t(nt);
  for (int t = 0; t < nt; ++t) {
    uint32_t s0 = uint32_t(t) * ch, e0 = std::min(N, s0 + ch);
    if (s0 >= e0) continue;
    pool.emplace_back([&, s0, e0]() {
      std::vector<float> ds;
      ds.reserve(256);
      for (uint32_t u = s0; u < e0; ++u) {
        uint64_t b = off[u], e = off[u + 1];
        uint32_t d = uint32_t(e - b);
        float qn = float(stars[u].adelic_q) / 255.0f;
        float cu = float(nodes[u].cited);
        uint16_t yr = nodes[u].year;
        if (yr > 0) {
          float dt1 = 1.0f + float(std::max(0, REF_YEAR - int(yr)));
          phi_rate[u] = qn * std::log10(1.0f + cu / dt1);
          phi_acc[u] = qn * std::log10(1.0f + cu / (dt1 * dt1));
        }
        if (d < 5) continue;
        ds.clear();
        float ux = x[u], uy = y[u], uz = z[u];
        uint64_t step = (d > 512) ? (d / 512) : 1;
        for (uint64_t p = b; p < e; p += step) {
          uint32_t v = adj[p];
          float dx = x[v] - ux, dy = y[v] - uy, dz = z[v] - uz;
          ds.push_back(std::sqrt(dx * dx + dy * dy + dz * dz + 1.0f));
        }
        std::sort(ds.begin(), ds.end());
        float d50 = ds[ds.size() / 2];
        float d90 = ds[std::min(ds.size() - 1, size_t(ds.size() * 0.90))];
        nov_g[u] = std::log(std::max(1.0f, d90) / std::max(1.0f, d50));
      }
    });
  }
  for (auto& th : pool) th.join();

  // 임의 상수 없는 분포 기반 분위수(p50, p90) 자동 도출
  std::vector<float> vn, va, vq;
  vn.reserve(N); va.reserve(N); vq.reserve(N);
  for (uint32_t u = 0; u < N; ++u) {
    uint32_t d = uint32_t(off[u + 1] - off[u]);
    if (d >= 15) {
      vn.push_back(nov_g[u]);
      if (nodes[u].year > 0) va.push_back(phi_acc[u]);
      vq.push_back(float(stars[u].adelic_q) / 255.0f);
    }
  }
  std::sort(vn.begin(), vn.end());
  std::sort(va.begin(), va.end());
  std::sort(vq.begin(), vq.end());
  auto qtile = [&](const std::vector<float>& a, double p) {
    return a.empty() ? 0.0f : a[std::min(a.size() - 1, size_t(p * (a.size() - 1)))];
  };
  const float nov_p90 = qtile(vn, 0.90);
  const float acc_p90 = qtile(va, 0.90);
  const float q_p50 = qtile(vq, 0.50);
  const float inv_log_deg = 1.0f / std::log1p(2000.0f);

  std::vector<InsightRec> recs(N);
  uint64_t c_jump = 0, c_rise = 0, c_cl = 0;
  for (uint32_t u = 0; u < N; ++u) {
    uint32_t d = uint32_t(off[u + 1] - off[u]);
    uint16_t yr = nodes[u].year;
    float qn = float(stars[u].adelic_q) / 255.0f;
    uint8_t prq = quant_range(phi_rate[u], 0.0f, 4.0f);
    uint8_t paq = quant_range(phi_acc[u], 0.0f, 3.5f);
    uint8_t dq = uint8_t(std::round(std::clamp(std::log1p(float(d)) * inv_log_deg, 0.0f, 1.0f) * 255.0f));
    uint8_t ngq = (d >= 5) ? quant_range(nov_g[u], 0.0f, 5.5f) : 0;
    uint8_t fl = 0;
    if (d >= 5) fl |= 1;
    // 기하적 이종 도약 (외부 fld 0%): deg>=15 & Nov_geom>=p90 & q>=p50
    if (d >= 15 && nov_g[u] >= nov_p90 && qn >= q_p50) { fl |= 2; c_jump++; }
    // 가교 가속 유속 상위 (연도/FWCI 하드컷 0개): deg>=15 & Φ̈_log>=p90
    if (d >= 15 && yr > 0 && phi_acc[u] >= acc_p90) { fl |= 4; c_rise++; }
    if (d >= 15) fl |= 8;
    if (d >= 30) fl |= 16;
    if (yr > 0 && yr <= 2005 && stars[u].adelic_q >= 160 && d >= 15) { fl |= 32; c_cl++; }
    recs[u] = InsightRec{yr, prq, dq, ngq, paq, fl, 0};
  }

  std::ofstream of(out_path, std::ios::binary);
  uint32_t magic = 0x33534E49u; // "INS3" little-endian
  of.write(reinterpret_cast<const char*>(&magic), 4);
  of.write(reinterpret_cast<const char*>(&N), 4);
  of.write(reinterpret_cast<const char*>(recs.data()), size_t(N) * sizeof(InsightRec));
  std::cout << std::fixed << std::setprecision(3)
            << "Thresholds(deg>=15): nov_p90=" << nov_p90
            << " acc_p90=" << acc_p90
            << " q_p50=" << q_p50 << "\n"
            << "Counts: geom_jump=" << c_jump
            << " rising_flux=" << c_rise
            << " classic_bridge=" << c_cl << "\n"
            << "Wrote " << out_path << " (" << (8 + size_t(N) * sizeof(InsightRec)) << " bytes)\n";
  return 0;
}
