#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

#pragma pack(push, 1)
struct Star3D {
  int16_t qx, qy, qz;
  uint8_t fld, dom, cited_log, is_conn, comm, adelic_q;
};
struct AdjHeader { uint32_t magic, n_nodes; uint64_t n_undir; };
struct EffResHeader { uint32_t magic, n_nodes; };
struct RawNodeHeader { uint32_t magic, n_nodes; };
struct RawNode {
  uint64_t oa_id; uint32_t cited; float fwci; uint16_t year;
  uint8_t dom, fld; uint16_t sf; uint8_t layer, flags;
};
#pragma pack(pop)

// 대칭 3x3 행렬 고유값 (내림차순 l1 >= l2 >= l3 >= 0, 해석적 Vieta 삼각함수 공식)
static inline void sym3_eigvals(double xx, double yy, double zz, double xy, double xz, double yz,
                                double& l1, double& l2, double& l3) {
  double q = (xx + yy + zz) / 3.0;
  double a00 = xx - q, a11 = yy - q, a22 = zz - q;
  double p2 = a00*a00 + a11*a11 + a22*a22 + 2.0*(xy*xy + xz*xz + yz*yz);
  if (p2 <= 1e-24) { l1 = l2 = l3 = std::max(0.0, q); return; }
  double p = std::sqrt(p2 / 6.0);
  double ip = 1.0 / p;
  double b00 = a00*ip, b11 = a11*ip, b22 = a22*ip;
  double b01 = xy*ip, b02 = xz*ip, b12 = yz*ip;
  double detB = b00*(b11*b22 - b12*b12) - b01*(b01*b22 - b12*b02) + b02*(b01*b12 - b11*b02);
  double r = std::clamp(detB * 0.5, -1.0, 1.0);
  double phi = std::acos(r) / 3.0;
  constexpr double TWO_PI_3 = 2.09439510239319549231;
  double e1 = q + 2.0 * p * std::cos(phi);
  double e3 = q + 2.0 * p * std::cos(phi + TWO_PI_3);
  double e2 = 3.0 * q - e1 - e3;
  // 정렬 보장 (내림차순)
  if (e1 < e2) std::swap(e1, e2);
  if (e2 < e3) std::swap(e2, e3);
  if (e1 < e2) std::swap(e1, e2);
  l1 = std::max(0.0, e1);
  l2 = std::max(0.0, e2);
  l3 = std::max(0.0, e3);
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <data_dir> [output.bin]\n";
    return 2;
  }
  const std::string data = argv[1];
  std::string out_path = argc >= 3 ? argv[2] : "";

  std::ifstream cf(data + "/coords_3d.bin", std::ios::binary);
  uint32_t cmagic, N; float rad;
  cf.read(reinterpret_cast<char*>(&cmagic), 4);
  cf.read(reinterpret_cast<char*>(&N), 4);
  cf.read(reinterpret_cast<char*>(&rad), 4);
  std::vector<Star3D> stars(N);
  cf.read(reinterpret_cast<char*>(stars.data()), size_t(N) * sizeof(Star3D));
  const float sc = rad / 32767.0f;
  std::vector<float> x(N), y(N), z(N);
  for (uint32_t i = 0; i < N; ++i) {
    x[i] = stars[i].qx * sc; y[i] = stars[i].qy * sc; z[i] = stars[i].qz * sc;
  }

  std::ifstream af(data + "/adj.bin", std::ios::binary);
  AdjHeader ah{}; af.read(reinterpret_cast<char*>(&ah), sizeof(ah));
  std::vector<uint64_t> off(N + 1);
  std::vector<uint32_t> adj(ah.n_undir * 2);
  af.read(reinterpret_cast<char*>(off.data()), (N + 1) * 8);
  af.read(reinterpret_cast<char*>(adj.data()), ah.n_undir * 2 * 4);

  std::vector<float> er(N, 0.0f), cond(N, 1.0f);
  std::ifstream ef(data + "/eff_res.bin", std::ios::binary);
  EffResHeader eh{};
  if (ef && ef.read(reinterpret_cast<char*>(&eh), sizeof(eh))) {
    ef.read(reinterpret_cast<char*>(er.data()), N * 4);
    std::vector<float> nz; nz.reserve(N);
    for (uint32_t i = 0; i < N; ++i) if (er[i] > 0.0f) nz.push_back(er[i]);
    std::sort(nz.begin(), nz.end());
    float p50 = nz.empty() ? 1.803f : std::max(0.1f, nz[nz.size()/2]);
    for (uint32_t i = 0; i < N; ++i) cond[i] = 1.0f / std::sqrt(1.0f + std::max(0.0f, er[i]) / p50);
  }

  std::ifstream nf(data + "/nodes.bin", std::ios::binary);
  RawNodeHeader nh{}; nf.read(reinterpret_cast<char*>(&nh), sizeof(nh));
  std::vector<RawNode> nodes(N);
  nf.read(reinterpret_cast<char*>(nodes.data()), size_t(N) * sizeof(RawNode));

  // morph_u8: low 2 bits = Westin argmax (0=미분류/deg<3, 1=매듭(S), 2=벽/계면(P), 3=필라멘트(L))
  //           high 6 bits = fractional anisotropy FA ∈ [0, 63]
  std::vector<uint8_t> morph(N, 0);
  std::vector<float> cL_arr(N, 0), cP_arr(N, 0), cS_arr(N, 0), fa_arr(N, 0);
  int nt = std::max(1, int(std::thread::hardware_concurrency()));
  std::vector<std::thread> pool;
  uint32_t ch = (N + uint32_t(nt) - 1u) / uint32_t(nt);
  for (int t = 0; t < nt; ++t) {
    uint32_t s0 = uint32_t(t) * ch, e0 = std::min(N, s0 + ch);
    if (s0 >= e0) continue;
    pool.emplace_back([&, s0, e0]() {
      for (uint32_t u = s0; u < e0; ++u) {
        uint64_t b = off[u], e = off[u + 1];
        uint32_t deg = uint32_t(e - b);
        if (deg < 3) continue;  // 3D 공분산 T_u의 3개 고유값(λ3 > 0 가능)이 기하학적으로 의미 있는 최소 차수
        double ux = x[u], uy = y[u], uz = z[u], cu = cond[u];
        double wsum = 0, txx = 0, tyy = 0, tzz = 0, txy = 0, txz = 0, tyz = 0;
        for (uint64_t p = b; p < e; ++p) {
          uint32_t v = adj[p];
          double dx = x[v] - ux, dy = y[v] - uy, dz = z[v] - uz;
          double d = std::sqrt(dx*dx + dy*dy + dz*dz + 1.0);
          double iw = std::sqrt(cu * cond[v]);
          double wd = iw * d;
          double id = 1.0 / d;
          double dhx = dx*id, dhy = dy*id, dhz = dz*id;
          wsum += iw;
          txx += wd*dhx*dhx; tyy += wd*dhy*dhy; tzz += wd*dhz*dhz;
          txy += wd*dhx*dhy; txz += wd*dhx*dhz; tyz += wd*dhy*dhz;
        }
        if (wsum <= 1e-9) continue;
        double iw = 1.0 / wsum;
        double l1, l2, l3;
        sym3_eigvals(txx*iw, tyy*iw, tzz*iw, txy*iw, txz*iw, tyz*iw, l1, l2, l3);
        if (l1 <= 1e-9) continue;
        // Westin (2002) 정통 대칭 심플렉스 (C_L + C_P + C_S ≡ 1):
        // (1,0,0)->필라멘트, (1,1,0)->벽/계면, (1,1,1)->매듭
        double tr = l1 + l2 + l3;
        double cL = (l1 - l2) / tr;
        double cP = 2.0 * (l2 - l3) / tr;
        double cS = 3.0 * l3 / tr;
        double lm = (l1 + l2 + l3) / 3.0;
        double num = (l1 - lm)*(l1 - lm) + (l2 - lm)*(l2 - lm) + (l3 - lm)*(l3 - lm);
        double den = l1*l1 + l2*l2 + l3*l3;
        double fa = (den > 1e-18) ? std::sqrt(1.5 * num / den) : 0.0;
        cL_arr[u] = float(cL); cP_arr[u] = float(cP); cS_arr[u] = float(cS); fa_arr[u] = float(fa);
        uint8_t cls = 1;  // 1=매듭(S)
        if (cL >= cP && cL >= cS) cls = 3;       // 3=필라멘트(L)
        else if (cP >= cS) cls = 2;              // 2=벽/계면(P)
        uint8_t fa_q = uint8_t(std::clamp(std::round(fa * 63.0), 0.0, 63.0));
        morph[u] = uint8_t((fa_q << 2) | cls);
      }
    });
  }
  for (auto& th : pool) th.join();

  uint64_t cnt[4] = {0, 0, 0, 0}, sum_q[4] = {0, 0, 0, 0}, sum_deg[4] = {0, 0, 0, 0};
  for (uint32_t i = 0; i < N; ++i) {
    int c = morph[i] & 3;
    cnt[c]++; sum_q[c] += stars[i].adelic_q; sum_deg[c] += (off[i+1] - off[i]);
  }
  const char* nm[4] = {"none(deg<3)", "knot(매듭)", "sheet(벽/계면)", "filament(필라멘트)"};
  std::cout << "=== Westin C_L+C_P+C_S=1 argmax (deg>=3) ===\n";
  for (int c = 0; c < 4; ++c) {
    double mq = cnt[c] ? double(sum_q[c]) / cnt[c] : 0;
    double md = cnt[c] ? double(sum_deg[c]) / cnt[c] : 0;
    std::cout << "  " << nm[c] << ": n=" << cnt[c]
              << " mean_q=" << std::fixed << std::setprecision(1) << mq
              << " mean_deg=" << md << "\n";
  }

  // 각 클래스별 인용 상위 5개 + shapeness 상위(deg>=20) 확인
  for (int c = 1; c <= 3; ++c) {
    std::vector<std::pair<double, uint32_t>> top;
    for (uint32_t i = 0; i < N; ++i) {
      if ((morph[i] & 3) != c) continue;
      uint32_t d = uint32_t(off[i+1] - off[i]);
      if (d < 20) continue;
      double sh = (c == 1) ? cS_arr[i] : (c == 2 ? cP_arr[i] : cL_arr[i]);
      top.push_back({sh * std::log1p(nodes[i].cited), i});
    }
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
    std::cout << "Top-5 " << nm[c] << " (deg>=20):\n";
    for (int k = 0; k < std::min<int>(5, top.size()); ++k) {
      uint32_t i = top[k].second;
      std::cout << "  W" << nodes[i].oa_id << " deg=" << (off[i+1]-off[i])
                << " cit=" << nodes[i].cited << " q=" << int(stars[i].adelic_q)
                << " (L=" << std::setprecision(2) << cL_arr[i]
                << " P=" << cP_arr[i] << " S=" << cS_arr[i] << " FA=" << fa_arr[i] << ")\n";
    }
  }

  if (!out_path.empty()) {
    std::ofstream of(out_path, std::ios::binary);
    uint32_t mm = 0x33504D43u; // "CMP3" little-endian
    of.write(reinterpret_cast<const char*>(&mm), 4);
    of.write(reinterpret_cast<const char*>(&N), 4);
    of.write(reinterpret_cast<const char*>(morph.data()), N);
    std::cout << "Wrote " << out_path << " (" << (8 + N) << " bytes)\n";
  }
  return 0;
}
