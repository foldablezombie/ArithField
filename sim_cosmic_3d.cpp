/**
 * sim_cosmic_3d.cpp
 *
 * ArithField — 산술적 구조와 벡터·텐서 기하에 기반한 자기조직화 네트워크 엔진
 * mera2 모드에서는 R₃ 수열로 초기 위치를 정하고 이웃 변위와 응력 텐서로 배치를 갱신한다.
 * 아래는 초기 실험 모드에서 사용한 기법과 출력 형식이다.
 *   1) 결정론적 3D 초기 시드: H D_e^-1 H^T 상위 비자명 고유벡터 (v_2, v_3, v_4)
 *   2) 척력 PPPM (Particle-Particle Particle-Mesh, 총 메모리 ~16 MB!):
 *      - 원거리: 32x32x32 초저해상도 3D FFT (macOS Accelerate vDSP 1D FFT 3축 분리, 단 ~1 MB!)
 *      - 근거리: Spatial Hash Grid (3x3x3 이웃 셀만 순회, 보이드 메모리 절약)
 *      - Sleeping: 후반 이동량 임계치 미만 노드 업데이트 생략
 *   3) 3D 볼록껍질 평균 폭 (Quickhull 0줄!):
 *      - 코시(Cauchy) 정리 + 게임 충돌감지 GJK Support(u) 동일 원리
 *      - Fibonacci Sphere 방향 u에 하이퍼에지 점을 내적해 argmax=-u, argmin=+u 당김!
 *      - k=2 직접 인용과 동일한 단위 인력 공식(alpha=0)으로 자연 통합
 *   4) 게임식 출력 포맷:
 *      - coords_3d.bin ("CW3D", int16 양자화 xyz + 메타 = 12 B/별 -> 10만 별 1.14 MB!)
 *      - edges_3d.bin  ("CE3D", 필터링 필라멘트 최대 260,000선 -> ~2.0 MB!)
 *      - meta_3d.json  (26개 분야 / 18개 인용군집 3D 중앙값 중심 + 검증 지표)
 *
 * 컴파일:
 *   clang++ -O3 -std=c++17 -Wall -Wextra -pthread sim_cosmic_3d.cpp -framework Accelerate -o sim_cosmic_3d
 */

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static constexpr double PI = 3.14159265358979323846;
static constexpr int F_LOG2 = 5;                  // 32x32x32 원거리 FFT (32,768셀, ~1 MB!)
static constexpr int F_N = 1 << F_LOG2;           // 32
static constexpr int F_SZ = F_N * F_N * F_N;      // 32,768
static constexpr int H_N = 64;                    // 근거리 Spatial Hash 격자 (64^3 = 262,144 버킷, ~1 MB)

#pragma pack(push, 1)
struct RawNodeHeader { uint32_t magic, n_nodes; };
struct RawNode {
  uint64_t oa_id;
  uint32_t cited;
  float fwci;
  uint16_t year;
  uint8_t dom, fld;
  uint16_t sf;
  uint8_t layer, flags;
};
struct AdjHeader { uint32_t magic, n_nodes; uint64_t n_undir; };
struct ObsHeader { uint32_t magic, n_nodes, n_events, total_refs; };
struct EffResHeader { uint32_t magic, n_nodes; };
struct LouvainHeader { uint32_t magic, n_nodes; };

// WebGL2 양자화 버텍스 레코드 (12 B/별 -> 100만 별도 GPU 12 MB!)
struct Star3D {
  int16_t qx, qy, qz;   // [-1000, +1000] -> [-32767, +32767]
  uint8_t fld;          // 11..36
  uint8_t dom;          // 1..4
  uint8_t cited_log;    // 0..63
  uint8_t is_conn;      // 0 or 1
  int8_t comm;          // Louvain rank (0..19, 그 외 -1)
  uint8_t adelic_q;     // 무지도 아델 장력(Louvain 인용군집 경계 불일치율, 0..255 = 0..100%)
};
// WebGL2 인스턴스드 엣지 레코드 (12 B/선, c_e 팔레트 공유!)
struct Edge3DRec {
  uint32_t u, v;
  uint16_t ctrl_idx;    // 0..n_ctrl-1 (0xFFFF = 직선)
  uint8_t flags;        // bit0 = 3D 아델 봉합선, bit1 = 하이퍼에지 제어점 보유
  uint8_t er_q;         // 정규화 유효저항 합 (0..255)
};
#pragma pack(pop)

// === 1) 3축 분리 32x32x32 원거리 3D FFT 반중력장 (~1 MB) ===
struct FarFft3D {
  FFTSetup setup;
  std::vector<float> rho_r, rho_i, tmp_r, tmp_i;
  std::vector<float> kx_r, kx_i, ky_r, ky_i, kz_r, kz_i;
  std::vector<float> gx, gy, gz;

  static inline int idx(int x, int y, int z) { return (z * F_N + y) * F_N + x; }

  // 32^3 배열에 대한 3축 1D in-place FFT (X -> Y -> Z)
  void fft3d(std::vector<float>& rr, std::vector<float>& ri, FFTDirection dir) const {
    float lr[F_N], li[F_N];
    DSPSplitComplex sc{lr, li};
    // X축
    for (int z = 0; z < F_N; ++z) {
      for (int y = 0; y < F_N; ++y) {
        int base = idx(0, y, z);
        std::memcpy(lr, &rr[base], F_N * sizeof(float));
        std::memcpy(li, &ri[base], F_N * sizeof(float));
        vDSP_fft_zip(setup, &sc, 1, F_LOG2, dir);
        std::memcpy(&rr[base], lr, F_N * sizeof(float));
        std::memcpy(&ri[base], li, F_N * sizeof(float));
      }
    }
    // Y축
    for (int z = 0; z < F_N; ++z) {
      for (int x = 0; x < F_N; ++x) {
        for (int y = 0; y < F_N; ++y) { int k = idx(x, y, z); lr[y] = rr[k]; li[y] = ri[k]; }
        vDSP_fft_zip(setup, &sc, 1, F_LOG2, dir);
        for (int y = 0; y < F_N; ++y) { int k = idx(x, y, z); rr[k] = lr[y]; ri[k] = li[y]; }
      }
    }
    // Z축
    for (int y = 0; y < F_N; ++y) {
      for (int x = 0; x < F_N; ++x) {
        for (int z = 0; z < F_N; ++z) { int k = idx(x, y, z); lr[z] = rr[k]; li[z] = ri[k]; }
        vDSP_fft_zip(setup, &sc, 1, F_LOG2, dir);
        for (int z = 0; z < F_N; ++z) { int k = idx(x, y, z); rr[k] = lr[z]; ri[k] = li[z]; }
      }
    }
  }

  FarFft3D()
      : rho_r(F_SZ, 0), rho_i(F_SZ, 0), tmp_r(F_SZ, 0), tmp_i(F_SZ, 0),
        kx_r(F_SZ, 0), kx_i(F_SZ, 0), ky_r(F_SZ, 0), ky_i(F_SZ, 0), kz_r(F_SZ, 0), kz_i(F_SZ, 0),
        gx(F_SZ, 0), gy(F_SZ, 0), gz(F_SZ, 0) {
    setup = vDSP_create_fftsetup(F_LOG2, kFFTRadix2);
    // 근거리 이중계산 방지를 위해 1.4셀 이상에서 매끄럽게 켜지는 원거리 커널
    const double eps2 = 1.8;
    for (int dz_i = 0; dz_i < F_N; ++dz_i) {
      int dz = (dz_i <= F_N / 2) ? dz_i : (dz_i - F_N);
      for (int dy_i = 0; dy_i < F_N; ++dy_i) {
        int dy = (dy_i <= F_N / 2) ? dy_i : (dy_i - F_N);
        for (int dx_i = 0; dx_i < F_N; ++dx_i) {
          int dx = (dx_i <= F_N / 2) ? dx_i : (dx_i - F_N);
          if (dx == 0 && dy == 0 && dz == 0) continue;
          double r2 = double(dx) * dx + double(dy) * dy + double(dz) * dz;
          double smooth = 1.0 - std::exp(-r2 / 3.0);  // 근거리 0 -> 원거리 1/r^2
          double inv = smooth / ((r2 + eps2) * std::sqrt(r2 + eps2));
          int k = idx(dx_i, dy_i, dz_i);
          kx_r[k] = float(dx * inv);
          ky_r[k] = float(dy * inv);
          kz_r[k] = float(dz * inv);
        }
      }
    }
    fft3d(kx_r, kx_i, kFFTDirection_Forward);
    fft3d(ky_r, ky_i, kFFTDirection_Forward);
    fft3d(kz_r, kz_i, kFFTDirection_Forward);
  }
  ~FarFft3D() { if (setup) vDSP_destroy_fftsetup(setup); }

  // 32^3 이차 B-스플라인(TSC, C^1 연속 2셀 지지) 가중치·도함수 (중앙차분 안전 범위 [2, F_N-3])
  static inline void tsc_w32(float f, int& ic, float w[3], float dw[3]) {
    ic = std::clamp(int(std::floor(f + 0.5f)), 2, F_N - 3);
    float d = f - float(ic);
    float dm = 0.5f - d, dp = 0.5f + d;
    w[0] = 0.5f * dm * dm;
    w[1] = 0.75f - d * d;
    w[2] = 0.5f * dp * dp;
    dw[0] = -dm;
    dw[1] = -2.0f * d;
    dw[2] = dp;
  }

  void compute(const std::vector<uint32_t>& active, const std::vector<float>& x,
               const std::vector<float>& y, const std::vector<float>& z,
               const std::vector<float>& mass, float& ox, float& oy, float& oz, float& cell) {
    float mn_x = 1e30f, mx_x = -1e30f, mn_y = 1e30f, mx_y = -1e30f, mn_z = 1e30f, mx_z = -1e30f;
    for (uint32_t i : active) {
      mn_x = std::min(mn_x, x[i]); mx_x = std::max(mx_x, x[i]);
      mn_y = std::min(mn_y, y[i]); mx_y = std::max(mx_y, y[i]);
      mn_z = std::min(mn_z, z[i]); mx_z = std::max(mx_z, z[i]);
    }
    float span = std::max({mx_x - mn_x, mx_y - mn_y, mx_z - mn_z}) * 1.18f + 16.0f;
    float cx = 0.5f * (mn_x + mx_x), cy = 0.5f * (mn_y + mx_y), cz = 0.5f * (mn_z + mx_z);
    // 중앙 절반(16/32)에 배치해 주기적 wrap-around 간섭 제거
    cell = span / (F_N * 0.50f);
    ox = cx - cell * (F_N * 0.5f);
    oy = cy - cell * (F_N * 0.5f);
    oz = cz - cell * (F_N * 0.5f);

    std::fill(rho_r.begin(), rho_r.end(), 0.0f);
    std::fill(rho_i.begin(), rho_i.end(), 0.0f);
    float inv_c = 1.0f / cell;
    for (uint32_t i : active) {
      int icx, icy, icz;
      float wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
      tsc_w32((x[i] - ox) * inv_c, icx, wx, dwx);
      tsc_w32((y[i] - oy) * inv_c, icy, wy, dwy);
      tsc_w32((z[i] - oz) * inv_c, icz, wz, dwz);
      float m = mass[i];
      for (int dz = 0; dz < 3; ++dz) {
        for (int dy = 0; dy < 3; ++dy) {
          float myz = m * wy[dy] * wz[dz];
          int b = ((icz + dz - 1) * F_N + (icy + dy - 1)) * F_N + (icx - 1);
          rho_r[b] += myz * wx[0];
          rho_r[b + 1] += myz * wx[1];
          rho_r[b + 2] += myz * wx[2];
        }
      }
    }
    fft3d(rho_r, rho_i, kFFTDirection_Forward);
    const float inv_sz = 1.0f / float(F_SZ);

    auto convolve_axis = [&](const std::vector<float>& kr, const std::vector<float>& ki,
                             std::vector<float>& out) {
      for (int k = 0; k < F_SZ; ++k) {
        float rr = rho_r[k], ri = rho_i[k];
        tmp_r[k] = (rr * kr[k] - ri * ki[k]) * inv_sz;
        tmp_i[k] = (rr * ki[k] + ri * kr[k]) * inv_sz;
      }
      fft3d(tmp_r, tmp_i, kFFTDirection_Inverse);
      out = tmp_r;
    };
    convolve_axis(kx_r, kx_i, gx);
    convolve_axis(ky_r, ky_i, gy);
    convolve_axis(kz_r, kz_i, gz);
  }

  inline void sample(float px, float py, float pz, float ox, float oy, float oz, float inv_c,
                     float& out_x, float& out_y, float& out_z) const {
    int icx, icy, icz;
    float wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
    tsc_w32((px - ox) * inv_c, icx, wx, dwx);
    tsc_w32((py - oy) * inv_c, icy, wy, dwy);
    tsc_w32((pz - oz) * inv_c, icz, wz, dwz);
    float sx = 0, sy = 0, sz = 0;
    for (int dz = 0; dz < 3; ++dz) {
      for (int dy = 0; dy < 3; ++dy) {
        float wyz = wy[dy] * wz[dz];
        int b = ((icz + dz - 1) * F_N + (icy + dy - 1)) * F_N + (icx - 1);
        for (int dx = 0; dx < 3; ++dx) {
          float w = wyz * wx[dx];
          sx += gx[b + dx] * w;
          sy += gy[b + dx] * w;
          sz += gz[b + dx] * w;
        }
      }
    }
    out_x = sx; out_y = sy; out_z = sz;
  }

  // 거시적 32^3 조석 텐서 T_ij = (∂_j g_i + ∂_i g_j)/2 - (tr/3) I (무스무딩, 연속 보간!)
  // 단일 스칼라 자유에너지용 정규화 거시 조석 불변량 𝒯(X) = ||T||² / (||T||² + ε²) ∈ [0, 1)
  inline float sample_tidal_invariant(float px, float py, float pz, float ox, float oy, float oz,
                                      float inv_c, float eps2, float* out_tn2 = nullptr) const {
    float dummyx = 0, dummyy = 0, dummyz = 0, tn = 0;
    sample_tidal_apply(px, py, pz, ox, oy, oz, inv_c, dummyx, dummyy, dummyz, 0.0f, 1.0f, &tn);
    float tn2 = tn * tn;
    if (out_tn2) *out_tn2 = tn2;
    return tn2 / (tn2 + eps2);
  }

  // 정확한 단일 행렬 TSC 수반 3D FFT: agx/agy/agz(∂E_tidal/∂g_q)를 켤레 커널 K* 와 합성곱해
  // 입자 질량 밀도에 대한 감도 퍼텐셜 ψ_T(32³) = ∂(Σ η_k ||T||²)/∂ρ_r 을 계산한다.
  // (기존 D_j↔TSC 불일치 및 음수 부호 오차 해소: FD 검증 ratio = +1.0005 ~ +1.0021)
  void compute_tidal_adjoint_exact(std::vector<float>& agx, std::vector<float>& agy,
                                   std::vector<float>& agz, std::vector<float>& psi_out) const {
    std::vector<float> pr(F_SZ, 0.0f), pi(F_SZ, 0.0f), zi(F_SZ, 0.0f);
    auto accum_axis = [&](std::vector<float>& ag, const std::vector<float>& kr,
                          const std::vector<float>& ki) {
      std::fill(zi.begin(), zi.end(), 0.0f);
      fft3d(ag, zi, kFFTDirection_Forward);
      for (int k = 0; k < F_SZ; ++k) {
        pr[k] += ag[k] * kr[k] + zi[k] * ki[k];
        pi[k] += zi[k] * kr[k] - ag[k] * ki[k];
      }
    };
    accum_axis(agx, kx_r, kx_i);
    accum_axis(agy, ky_r, ky_i);
    accum_axis(agz, kz_r, kz_i);
    const float inv_sz = 1.0f / float(F_SZ);
    for (int k = 0; k < F_SZ; ++k) { pr[k] *= inv_sz; pi[k] *= inv_sz; }
    fft3d(pr, pi, kFFTDirection_Inverse);
    psi_out = std::move(pr);
  }

  // 양의 부호 1× TSC 기울기 +∇ψ (E_var = Σ ρ_k P_k (1-γ𝒯_k)/(1+λτ̄_k) 의 정확한 변분 힘)
  // -∂E_var/∂x_u / m_u = +(2·k_press / (dpress.inv_c · fcell)) · ∇_f ψ_T
  inline void sample_grad_pos(const std::vector<float>& field, float px, float py, float pz,
                              float ox, float oy, float oz, float inv_c,
                              float& out_x, float& out_y, float& out_z) const {
    int icx, icy, icz;
    float wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
    tsc_w32((px - ox) * inv_c, icx, wx, dwx);
    tsc_w32((py - oy) * inv_c, icy, wy, dwy);
    tsc_w32((pz - oz) * inv_c, icz, wz, dwz);
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    for (int dz = 0; dz < 3; ++dz) {
      for (int dy = 0; dy < 3; ++dy) {
        int b = ((icz + dz - 1) * F_N + (icy + dy - 1)) * F_N + (icx - 1);
        float f0 = field[b], f1 = field[b + 1], f2 = field[b + 2];
        float fw = f0 * wx[0] + f1 * wx[1] + f2 * wx[2];
        float dfw = f0 * dwx[0] + f1 * dwx[1] + f2 * dwx[2];
        sx += dfw * (wy[dy] * wz[dz]);
        sy += fw * (dwy[dy] * wz[dz]);
        sz += fw * (wy[dy] * dwz[dz]);
      }
    }
    out_x = sx; out_y = sy; out_z = sz;
  }

  inline void sample_tidal_apply(float px, float py, float pz, float ox, float oy, float oz,
                                 float inv_c, float& fx, float& fy, float& fz,
                                 float gamma, float eps, float* out_tnorm = nullptr) const {
    int icx, icy, icz;
    float wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
    tsc_w32((px - ox) * inv_c, icx, wx, dwx);
    tsc_w32((py - oy) * inv_c, icy, wy, dwy);
    tsc_w32((pz - oz) * inv_c, icz, wz, dwz);
    float dxx = 0, dyy = 0, dzz = 0, dxy = 0, dxz = 0, dyz = 0;
    float dgx_y = 0, dgy_x = 0, dgx_z = 0, dgz_x = 0, dgy_z = 0, dgz_y = 0;
    for (int dz = 0; dz < 3; ++dz) {
      for (int dy = 0; dy < 3; ++dy) {
        int b = ((icz + dz - 1) * F_N + (icy + dy - 1)) * F_N + (icx - 1);
        float w_yz = wy[dy] * wz[dz], dwy_z = dwy[dy] * wz[dz], wy_dz = wy[dy] * dwz[dz];
        for (int dx = 0; dx < 3; ++dx) {
          float gxv = gx[b + dx], gyv = gy[b + dx], gzv = gz[b + dx];
          float cx = dwx[dx] * w_yz, cy = wx[dx] * dwy_z, cz = wx[dx] * wy_dz;
          dxx += gxv * cx; dgx_y += gxv * cy; dgx_z += gxv * cz;
          dgy_x += gyv * cx; dyy += gyv * cy; dgy_z += gyv * cz;
          dgz_x += gzv * cx; dgz_y += gzv * cy; dzz += gzv * cz;
        }
      }
    }
    dxx *= 2.0f; dyy *= 2.0f; dzz *= 2.0f;
    dxy = dgx_y + dgy_x; dxz = dgx_z + dgz_x; dyz = dgy_z + dgz_y;
    float tr3 = (dxx + dyy + dzz) * (1.0f / 3.0f);
    float txx = dxx - tr3, tyy = dyy - tr3, tzz = dzz - tr3;
    float tnorm = std::sqrt(txx * txx + tyy * tyy + tzz * tzz +
                            2.0f * (dxy * dxy + dxz * dxz + dyz * dyz));
    if (out_tnorm) *out_tnorm = tnorm;
    float w = gamma / (tnorm + eps);
    float gx0 = fx, gy0 = fy, gz0 = fz;
    // 원거리 반발장 기울기 T_xx > 0이 능선 수직 방향이므로 (I - w T)로 단면 외향 압력을 낮춤
    fx = gx0 - w * (txx * gx0 + dxy * gy0 + dxz * gz0);
    fy = gy0 - w * (dxy * gx0 + tyy * gy0 + dyz * gz0);
    fz = gz0 - w * (dxz * gx0 + dyz * gy0 + tzz * gz0);
  }
};

// === 2a) 게임 물리식 64³ 밀도-압력장 (PIC/SPH -∇log1p(ρ), 단 1 MB, O(N) 완전 병렬 안전!) ===
// visited 캡이 있는 SpatialHash와 달리 밀집 코어 안의 수천~수만 별 전부를 동시에 밀어내
// 1M 데이터에서 거대 군집 4~6개가 한 점(8~25유닛)으로 붕괴하는 현상을 원천 차단한다!
struct DensityPressure64 {
  static constexpr int G = 64;
  static constexpr int GSZ = G * G * G;
  std::vector<float> rho, tmp, chi;  // chi: 전변분 감도 ∂(ρμ)/∂τ̄ = λ·μ/(1+λτ̄)·ρ/(ρ+reg)
  float ox = 0, oy = 0, oz = 0, inv_c = 1.0f;
  bool use_tsc = false;  // true일 때 이차 B-스플라인(TSC, C^1 연속 2셀 지지) + 정확한 전치 사용

  DensityPressure64() : rho(GSZ, 0.0f), tmp(GSZ, 0.0f), chi(GSZ, 0.0f) {}
  static inline int gidx(int ix, int iy, int iz) { return (iz * G + iy) * G + ix; }

  // 1D 이차 B-스플라인(TSC) 가중치와 연속 도함수 (지지 범위: [ic-1, ic, ic+1])
  static inline void tsc_w(float f, int& ic, float w[3], float dw[3]) {
    ic = std::clamp(int(std::floor(f + 0.5f)), 1, G - 2);
    float d = f - float(ic);
    float dm = 0.5f - d, dp = 0.5f + d;
    w[0] = 0.5f * dm * dm;
    w[1] = 0.75f - d * d;
    w[2] = 0.5f * dp * dp;
    dw[0] = -dm;
    dw[1] = -2.0f * d;
    dw[2] = dp;
  }

  void build(const std::vector<uint32_t>& active, const std::vector<float>& x,
             const std::vector<float>& y, const std::vector<float>& z,
             const std::vector<float>& mass, bool norm_by_mass = false,
             bool smooth_for_hessian = false, float korteweg_kappa = 0.0f) {
    float mn_x = 1e30f, mx_x = -1e30f, mn_y = 1e30f, mx_y = -1e30f, mn_z = 1e30f, mx_z = -1e30f;
    double m_tot = 0.0;
    use_tsc = false;
    for (uint32_t u : active) {
      mn_x = std::min(mn_x, x[u]); mx_x = std::max(mx_x, x[u]);
      mn_y = std::min(mn_y, y[u]); mx_y = std::max(mx_y, y[u]);
      mn_z = std::min(mn_z, z[u]); mx_z = std::max(mx_z, z[u]);
      m_tot += mass[u];
    }
    float span = std::max({mx_x - mn_x, mx_y - mn_y, mx_z - mn_z}) * 1.12f + 16.0f;
    float c = span / float(G - 4);
    inv_c = 1.0f / c;
    ox = 0.5f * (mn_x + mx_x) - c * (G * 0.5f);
    oy = 0.5f * (mn_y + mx_y) - c * (G * 0.5f);
    oz = 0.5f * (mn_z + mx_z) - c * (G * 0.5f);

    std::fill(rho.begin(), rho.end(), 0.0f);
    for (uint32_t u : active) {
      float fx = (x[u] - ox) * inv_c, fy = (y[u] - oy) * inv_c, fz = (z[u] - oz) * inv_c;
      int ix = std::clamp(int(fx), 1, G - 3);
      int iy = std::clamp(int(fy), 1, G - 3);
      int iz = std::clamp(int(fz), 1, G - 3);
      float tx = fx - ix, ty = fy - iy, tz = fz - iz, m = mass[u];
      for (int dz = 0; dz <= 1; ++dz) {
        float wz = dz ? tz : (1.0f - tz);
        for (int dy = 0; dy <= 1; ++dy) {
          float wy = dy ? ty : (1.0f - ty);
          for (int dx = 0; dx <= 1; ++dx) {
            float wx = dx ? tx : (1.0f - tx);
            rho[gidx(ix + dx, iy + dy, iz + dz)] += m * wx * wy * wz;
          }
        }
      }
    }
    // 로그 압력 P = log1p(rho / rho_ref) 변환 (newton 모드에선 총 질량 기준 무차원 밀도비 사용!)
    const float scale = norm_by_mass ? float(4096.0 / std::max(1.0, m_tot)) : 0.5f;
    for (int k = 0; k < GSZ; ++k) rho[k] = std::log1p(rho[k] * scale);
    // 2차 미분(헤시안 ∇∇P)에서 단일 셀 포아송 잡음을 억제하는 1-pass 분리형 [0.25, 0.5, 0.25] 스무딩
    if (smooth_for_hessian) {
      for (int iz = 0; iz < G; ++iz)
        for (int iy = 0; iy < G; ++iy)
          for (int ix = 0; ix < G; ++ix) {
            float c = rho[gidx(ix, iy, iz)] * 0.5f;
            float l = rho[gidx(std::max(0, ix - 1), iy, iz)] * 0.25f;
            float r = rho[gidx(std::min(G - 1, ix + 1), iy, iz)] * 0.25f;
            tmp[gidx(ix, iy, iz)] = l + c + r;
          }
      for (int iz = 0; iz < G; ++iz)
        for (int iy = 0; iy < G; ++iy)
          for (int ix = 0; ix < G; ++ix) {
            float c = tmp[gidx(ix, iy, iz)] * 0.5f;
            float l = tmp[gidx(ix, std::max(0, iy - 1), iz)] * 0.25f;
            float r = tmp[gidx(ix, std::min(G - 1, iy + 1), iz)] * 0.25f;
            rho[gidx(ix, iy, iz)] = l + c + r;
          }
      for (int iz = 0; iz < G; ++iz)
        for (int iy = 0; iy < G; ++iy)
          for (int ix = 0; ix < G; ++ix) {
            float c = rho[gidx(ix, iy, iz)] * 0.5f;
            float l = rho[gidx(ix, iy, std::max(0, iz - 1))] * 0.25f;
            float r = rho[gidx(ix, iy, std::min(G - 1, iz + 1))] * 0.25f;
            tmp[gidx(ix, iy, iz)] = l + c + r;
          }
      rho.swap(tmp);
    }
    // 코르테베그/칸-힐리어드 단일 화학퍼텐셜: mu = P - kappa * ΔP (임의 스무딩 0회, 100% 보존력!)
    // 자유에너지 E = ∫ (α P log P + (κ/2) |∇P|²) dx 의 정확한 변분 μ = δE/δρ 이며,
    // 단일 셀 고주파 스파이크를 억제하면서 계면(군집↔공동)을 매끄럽게 유지한다.
    if (korteweg_kappa > 0.0f) {
      std::fill(tmp.begin(), tmp.end(), 0.0f);
      for (int iz = 1; iz < G - 1; ++iz)
        for (int iy = 1; iy < G - 1; ++iy)
          for (int ix = 1; ix < G - 1; ++ix) {
            float p0 = rho[gidx(ix, iy, iz)];
            float lap = rho[gidx(ix + 1, iy, iz)] + rho[gidx(ix - 1, iy, iz)] +
                        rho[gidx(ix, iy + 1, iz)] + rho[gidx(ix, iy - 1, iz)] +
                        rho[gidx(ix, iy, iz + 1)] + rho[gidx(ix, iy, iz - 1)] - 6.0f * p0;
            tmp[gidx(ix, iy, iz)] = p0 - korteweg_kappa * lap;
          }
      rho.swap(tmp);
    }
  }

  // 단일 스칼라 화학퍼텐셜 μ(X) = P(X) * (1 - γ_var·𝒯(X)) / (1 + λ_var·τ̄(X))
  // F_press = -∇μ(X) 는 임의 곱셈 보정 없이 ∇×F_press ≡ 0 을 정확히 만족하는 보존력!
  void build_variational(const std::vector<uint32_t>& active, const std::vector<float>& x,
                         const std::vector<float>& y, const std::vector<float>& z,
                         const std::vector<float>& mass, const std::vector<float>& tau_u,
                         float tau_ref, const FarFft3D& far_fft, float fox, float foy, float foz,
                         float finv_c, float t_eps2, float gamma_var, float lambda_var,
                         std::vector<float>* out_agx = nullptr,
                         std::vector<float>* out_agy = nullptr,
                         std::vector<float>* out_agz = nullptr) {
    float mn_x = 1e30f, mx_x = -1e30f, mn_y = 1e30f, mx_y = -1e30f, mn_z = 1e30f, mx_z = -1e30f;
    double m_tot = 0.0;
    use_tsc = false;
    for (uint32_t u : active) {
      mn_x = std::min(mn_x, x[u]); mx_x = std::max(mx_x, x[u]);
      mn_y = std::min(mn_y, y[u]); mx_y = std::max(mx_y, y[u]);
      mn_z = std::min(mn_z, z[u]); mx_z = std::max(mx_z, z[u]);
      m_tot += mass[u];
    }
    float span = std::max({mx_x - mn_x, mx_y - mn_y, mx_z - mn_z}) * 1.12f + 16.0f;
    float c = span / float(G - 4);
    inv_c = 1.0f / c;
    ox = 0.5f * (mn_x + mx_x) - c * (G * 0.5f);
    oy = 0.5f * (mn_y + mx_y) - c * (G * 0.5f);
    oz = 0.5f * (mn_z + mx_z) - c * (G * 0.5f);

    use_tsc = true;
    std::fill(rho.begin(), rho.end(), 0.0f);
    std::fill(tmp.begin(), tmp.end(), 0.0f);  // tmp: 질량 가중 아델릭 응력 밀도(ρ·τ)
    const float inv_tref = 1.0f / std::max(1.0f, tau_ref);
    // 이차 B-스플라인(TSC) 27셀 스플랫: 힘의 정확한 전치(Exact Adjoint)와 동일한 2셀 C^1 지지 사용
    auto splat_range = [&](size_t s0, size_t e0, std::vector<float>& rbuf,
                           std::vector<float>& tbuf) {
      for (size_t idx_a = s0; idx_a < e0; ++idx_a) {
        uint32_t u = active[idx_a];
        int ix, iy, iz;
        float wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
        tsc_w((x[u] - ox) * inv_c, ix, wx, dwx);
        tsc_w((y[u] - oy) * inv_c, iy, wy, dwy);
        tsc_w((z[u] - oz) * inv_c, iz, wz, dwz);
        float m = mass[u];
        // 단위 스케일 tanh(τ_u / τ_ref): 임의의 0.5 배수 없이 평균 응력에서 포화 전이
        float mt = m * std::tanh(tau_u[u] * inv_tref);
        for (int dz = 0; dz < 3; ++dz) {
          for (int dy = 0; dy < 3; ++dy) {
            float wyz = wy[dy] * wz[dz];
            float myz = m * wyz, tyz = mt * wyz;
            int base = ((iz + dz - 1) * G + (iy + dy - 1)) * G + (ix - 1);
            rbuf[base] += myz * wx[0];
            rbuf[base + 1] += myz * wx[1];
            rbuf[base + 2] += myz * wx[2];
            tbuf[base] += tyz * wx[0];
            tbuf[base + 1] += tyz * wx[1];
            tbuf[base + 2] += tyz * wx[2];
          }
        }
      }
    };
    const int ntb = std::min(8, int(std::max(1u, std::thread::hardware_concurrency())));
    if (active.size() > 65536 && ntb > 1) {
      // 대규모 입력에서는 스레드별 64^3 로컬 버퍼(총 <=16 MB)에 병렬 누적 후 합산해 2배 가속한다.
      std::vector<std::vector<float>> lr(ntb, std::vector<float>(GSZ, 0.0f));
      std::vector<std::vector<float>> lt(ntb, std::vector<float>(GSZ, 0.0f));
      const size_t ch = (active.size() + size_t(ntb) - 1) / size_t(ntb);
      std::vector<std::thread> pl;
      for (int t = 0; t < ntb; ++t) {
        size_t s0 = size_t(t) * ch, e0 = std::min(active.size(), s0 + ch);
        if (s0 < e0) pl.emplace_back([&, t, s0, e0]() { splat_range(s0, e0, lr[t], lt[t]); });
      }
      for (auto& th : pl) th.join();
      for (int t = 0; t < ntb; ++t) {
        for (int k = 0; k < GSZ; ++k) {
          rho[k] += lr[t][k];
          tmp[k] += lt[t][k];
        }
      }
    } else {
      splat_range(0, active.size(), rho, tmp);
    }
    const float scale = float(4096.0 / std::max(1.0, m_tot));
    // 단위 셀 평균 밀도(m_tot / 64³) 기준 정규화 (임의의 0.25 배수 제거)
    const float reg = float(m_tot / double(GSZ)) + 1e-4f;
    std::fill(chi.begin(), chi.end(), 0.0f);
    if (out_agx) {
      out_agx->assign(F_SZ, 0.0f);
      out_agy->assign(F_SZ, 0.0f);
      out_agz->assign(F_SZ, 0.0f);
    }
    for (int iz = 0; iz < G; ++iz) {
      float pz = (iz + 0.5f) * c + oz;
      for (int iy = 0; iy < G; ++iy) {
        float py = (iy + 0.5f) * c + oy;
        for (int ix = 0; ix < G; ++ix) {
          float px = (ix + 0.5f) * c + ox;
          int k = gidx(ix, iy, iz);
          float p_val = std::log1p(rho[k] * scale);
          if (p_val <= 1e-6f) { rho[k] = 0.0f; continue; }
          float tn2 = 0.0f;
          float t_inv = (gamma_var > 0.0f)
                            ? far_fft.sample_tidal_invariant(px, py, pz, fox, foy, foz, finv_c, t_eps2, &tn2)
                            : 0.0f;
          float rho_k = rho[k];
          float denom_r = rho_k + reg;
          float tau_bar = (lambda_var > 0.0f) ? (tmp[k] / denom_r) : 0.0f;
          float inv_d = 1.0f / (1.0f + lambda_var * tau_bar);
          float mu_k = p_val * (1.0f - gamma_var * t_inv) * inv_d;
          rho[k] = mu_k;
          if (lambda_var > 0.0f) {
            // 전변분 역반응 계수: -∂(ρ_k μ_k)/∂(ρ_k τ̄_k) = λ·μ_k / (1+λτ̄_k) · ρ_k/(ρ_k+reg)
            chi[k] = (lambda_var * mu_k * inv_d) * (rho_k / denom_r);
          }
          if (out_agx && gamma_var > 0.0f) {
            // 단일 연산자 TSC 도함수 전치 누적: sample_tidal_apply 가 tn2 = 4·||T_tsc||² 이므로 s_q = 4·η_k
            float dT_dtn2 = t_eps2 / ((tn2 + t_eps2) * (tn2 + t_eps2));
            float eta_k = gamma_var * (rho_k * p_val * inv_d) * dT_dtn2;
            int qcx, qcy, qcz;
            float fwx[3], fwy[3], fwz[3], fdwx[3], fdwy[3], fdwz[3];
            FarFft3D::tsc_w32((px - fox) * finv_c, qcx, fwx, fdwx);
            FarFft3D::tsc_w32((py - foy) * finv_c, qcy, fwy, fdwy);
            FarFft3D::tsc_w32((pz - foz) * finv_c, qcz, fwz, fdwz);
            float dxx = 0, dyy = 0, dzz = 0, gxy = 0, gyx = 0, gxz = 0, gzx = 0, gyz = 0, gzy = 0;
            for (int dz = 0; dz < 3; ++dz) {
              for (int dy = 0; dy < 3; ++dy) {
                int qb = ((qcz + dz - 1) * F_N + (qcy + dy - 1)) * F_N + (qcx - 1);
                float wyz = fwy[dy] * fwz[dz];
                float dwy_z = fdwy[dy] * fwz[dz], wy_dz = fwy[dy] * fdwz[dz];
                for (int dx = 0; dx < 3; ++dx) {
                  float gxv = far_fft.gx[qb + dx], gyv = far_fft.gy[qb + dx], gzv = far_fft.gz[qb + dx];
                  float cx = fdwx[dx] * wyz, cy = fwx[dx] * dwy_z, cz = fwx[dx] * wy_dz;
                  dxx += gxv * cx; gxy += gxv * cy; gxz += gxv * cz;
                  gyx += gyv * cx; dyy += gyv * cy; gyz += gyv * cz;
                  gzx += gzv * cx; gzy += gzv * cy; dzz += gzv * cz;
                }
              }
            }
            dxx *= 2.0f; dyy *= 2.0f; dzz *= 2.0f;
            float dxy = gxy + gyx, dxz = gxz + gzx, dyz = gyz + gzy;
            float tr3 = (dxx + dyy + dzz) * (1.0f / 3.0f);
            float s_q = 4.0f * eta_k;
            float qxx = s_q * (dxx - tr3), qyy = s_q * (dyy - tr3), qzz = s_q * (dzz - tr3);
            float qxy = s_q * dxy, qxz = s_q * dxz, qyz = s_q * dyz;
            for (int dz = 0; dz < 3; ++dz) {
              for (int dy = 0; dy < 3; ++dy) {
                int qb = ((qcz + dz - 1) * F_N + (qcy + dy - 1)) * F_N + (qcx - 1);
                float wyz = fwy[dy] * fwz[dz];
                float dwy_z = fdwy[dy] * fwz[dz], wy_dz = fwy[dy] * fdwz[dz];
                for (int dx = 0; dx < 3; ++dx) {
                  int qi = qb + dx;
                  float cx = fdwx[dx] * wyz, cy = fwx[dx] * dwy_z, cz = fwx[dx] * wy_dz;
                  (*out_agx)[qi] += qxx * cx + qxy * cy + qxz * cz;
                  (*out_agy)[qi] += qxy * cx + qyy * cy + qyz * cz;
                  (*out_agz)[qi] += qxz * cx + qyz * cy + qzz * cz;
                }
              }
            }
          }
        }
      }
    }
  }

  // 전변분 감도장 χ(X) 보간 (use_tsc 시 동일한 이차 B-스플라인 TSC 보간 사용)
  inline float query_chi_trilinear(float ux, float uy, float uz) const {
    if (use_tsc) {
      int cx0, cy0, cz0;
      float wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
      tsc_w((ux - ox) * inv_c, cx0, wx, dwx);
      tsc_w((uy - oy) * inv_c, cy0, wy, dwy);
      tsc_w((uz - oz) * inv_c, cz0, wz, dwz);
      float acc = 0.0f;
      for (int dz = 0; dz < 3; ++dz) {
        for (int dy = 0; dy < 3; ++dy) {
          int b = ((cz0 + dz - 1) * G + (cy0 + dy - 1)) * G + (cx0 - 1);
          acc += (wy[dy] * wz[dz]) * (wx[0] * chi[b] + wx[1] * chi[b + 1] + wx[2] * chi[b + 2]);
        }
      }
      return acc;
    }
    float gpx = std::clamp((ux - ox) * inv_c, 1.0f, float(G - 3) + 0.999f);
    float gpy = std::clamp((uy - oy) * inv_c, 1.0f, float(G - 3) + 0.999f);
    float gpz = std::clamp((uz - oz) * inv_c, 1.0f, float(G - 3) + 0.999f);
    int ix = int(gpx), iy = int(gpy), iz = int(gpz);
    float tx = gpx - ix, ty = gpy - iy, tz = gpz - iz;
    float acc = 0.0f;
    for (int dz = 0; dz <= 1; ++dz) {
      float wz = dz ? tz : (1.0f - tz);
      int cz = iz + dz;
      for (int dy = 0; dy <= 1; ++dy) {
        float wy = dy ? ty : (1.0f - ty);
        int cy = iy + dy;
        for (int dx = 0; dx <= 1; ++dx) {
          float w = (dx ? tx : (1.0f - tx)) * wy * wz;
          acc += chi[gidx(ix + dx, cy, cz)] * w;
        }
      }
    }
    return acc;
  }

  // 연속 -∇μ 보간: use_tsc=true 시 이차 B-스플라인(TSC, C^1 연속 2셀 스무딩)의 정확한 이산 전치(Adjoint)
  // 기존 중앙차분 -(r[+1]-r[-1])와 스케일(×2)을 정확히 맞추면서 격자 경계 기울기 불일치를 해소한다.
  inline void query_force_trilinear(float ux, float uy, float uz, float& fx, float& fy,
                                    float& fz) const {
    if (use_tsc) {
      int cx0, cy0, cz0;
      float wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
      tsc_w((ux - ox) * inv_c, cx0, wx, dwx);
      tsc_w((uy - oy) * inv_c, cy0, wy, dwy);
      tsc_w((uz - oz) * inv_c, cz0, wz, dwz);
      float gx_acc = 0.0f, gy_acc = 0.0f, gz_acc = 0.0f;
      // 3축 분리 축약(register-friendly): z축 -> y축 -> x축 순서로 27셀 1회만 읽는다.
      for (int dx = 0; dx < 3; ++dx) {
        float sy = 0.0f, dsy = 0.0f, dzs = 0.0f;
        for (int dy = 0; dy < 3; ++dy) {
          int b0 = ((cz0 - 1) * G + (cy0 + dy - 1)) * G + (cx0 + dx - 1);
          float v0 = rho[b0], v1 = rho[b0 + G * G], v2 = rho[b0 + 2 * G * G];
          float sz = wz[0] * v0 + wz[1] * v1 + wz[2] * v2;
          float dsz = dwz[0] * v0 + dwz[1] * v1 + dwz[2] * v2;
          sy += wy[dy] * sz;
          dsy += dwy[dy] * sz;
          dzs += wy[dy] * dsz;
        }
        gx_acc += dwx[dx] * sy;
        gy_acc += wx[dx] * dsy;
        gz_acc += wx[dx] * dzs;
      }
      fx = -2.0f * gx_acc;
      fy = -2.0f * gy_acc;
      fz = -2.0f * gz_acc;
      return;
    }
    float gpx = std::clamp((ux - ox) * inv_c, 1.0f, float(G - 3) + 0.999f);
    float gpy = std::clamp((uy - oy) * inv_c, 1.0f, float(G - 3) + 0.999f);
    float gpz = std::clamp((uz - oz) * inv_c, 1.0f, float(G - 3) + 0.999f);
    int ix = int(gpx), iy = int(gpy), iz = int(gpz);
    float tx = gpx - ix, ty = gpy - iy, tz = gpz - iz;
    float sx = 0, sy = 0, sz = 0;
    for (int dz = 0; dz <= 1; ++dz) {
      float wz = dz ? tz : (1.0f - tz);
      int cz = iz + dz;
      for (int dy = 0; dy <= 1; ++dy) {
        float wy = dy ? ty : (1.0f - ty);
        int cy = iy + dy;
        for (int dx = 0; dx <= 1; ++dx) {
          float w = (dx ? tx : (1.0f - tx)) * wy * wz;
          int cx = ix + dx;
          sx += -(rho[gidx(cx + 1, cy, cz)] - rho[gidx(cx - 1, cy, cz)]) * w;
          sy += -(rho[gidx(cx, cy + 1, cz)] - rho[gidx(cx, cy - 1, cz)]) * w;
          sz += -(rho[gidx(cx, cy, cz + 1)] - rho[gidx(cx, cy, cz - 1)]) * w;
        }
      }
    }
    fx = sx; fy = sy; fz = sz;
  }

  // 스무딩 0회 + 삼중선형 보간 -∇log1p(ρ) 위에서 3x3 무대각합 헤시안 S = ∇∇P - (tr/3)I 직접 적용
  inline void query_tensor_trilinear(float ux, float uy, float uz, float& fx, float& fy, float& fz,
                                     float gamma, float eps, float* out_snorm = nullptr) const {
    float gpx = std::clamp((ux - ox) * inv_c, 1.0f, float(G - 3) + 0.999f);
    float gpy = std::clamp((uy - oy) * inv_c, 1.0f, float(G - 3) + 0.999f);
    float gpz = std::clamp((uz - oz) * inv_c, 1.0f, float(G - 3) + 0.999f);
    int ix = int(gpx), iy = int(gpy), iz = int(gpz);
    float tx = gpx - ix, ty = gpy - iy, tz = gpz - iz;
    float gx = 0, gy = 0, gz = 0, hxx = 0, hyy = 0, hzz = 0, hxy = 0, hxz = 0, hyz = 0;
    for (int dz = 0; dz <= 1; ++dz) {
      float wz = dz ? tz : (1.0f - tz);
      int cz = iz + dz;
      for (int dy = 0; dy <= 1; ++dy) {
        float wy = dy ? ty : (1.0f - ty);
        int cy = iy + dy;
        for (int dx = 0; dx <= 1; ++dx) {
          float w = (dx ? tx : (1.0f - tx)) * wy * wz;
          int cx = ix + dx;
          float p0 = rho[gidx(cx, cy, cz)];
          float pxp = rho[gidx(cx + 1, cy, cz)], pxm = rho[gidx(cx - 1, cy, cz)];
          float pyp = rho[gidx(cx, cy + 1, cz)], pym = rho[gidx(cx, cy - 1, cz)];
          float pzp = rho[gidx(cx, cy, cz + 1)], pzm = rho[gidx(cx, cy, cz - 1)];
          gx += -(pxp - pxm) * w;
          gy += -(pyp - pym) * w;
          gz += -(pzp - pzm) * w;
          hxx += (pxp - 2.0f * p0 + pxm) * w;
          hyy += (pyp - 2.0f * p0 + pym) * w;
          hzz += (pzp - 2.0f * p0 + pzm) * w;
          hxy += 0.25f * (rho[gidx(cx + 1, cy + 1, cz)] - rho[gidx(cx + 1, cy - 1, cz)] -
                          rho[gidx(cx - 1, cy + 1, cz)] + rho[gidx(cx - 1, cy - 1, cz)]) * w;
          hxz += 0.25f * (rho[gidx(cx + 1, cy, cz + 1)] - rho[gidx(cx + 1, cy, cz - 1)] -
                          rho[gidx(cx - 1, cy, cz + 1)] + rho[gidx(cx - 1, cy, cz - 1)]) * w;
          hyz += 0.25f * (rho[gidx(cx, cy + 1, cz + 1)] - rho[gidx(cx, cy + 1, cz - 1)] -
                          rho[gidx(cx, cy - 1, cz + 1)] + rho[gidx(cx, cy - 1, cz - 1)]) * w;
        }
      }
    }
    float tr3 = (hxx + hyy + hzz) * (1.0f / 3.0f);
    float sxx = hxx - tr3, syy = hyy - tr3, szz = hzz - tr3;
    float snorm = std::sqrt(sxx * sxx + syy * syy + szz * szz +
                            2.0f * (hxy * hxy + hxz * hxz + hyz * hyz));
    if (out_snorm) *out_snorm = snorm;
    float wt = gamma / (snorm + eps);
    fx = gx + wt * (sxx * gx + hxy * gy + hxz * gz);
    fy = gy + wt * (hxy * gx + syy * gy + hyz * gz);
    fz = gz + wt * (hxz * gx + hyz * gy + szz * gz);
  }

  inline void query_force(float ux, float uy, float uz, float& fx, float& fy, float& fz) const {
    int ix = std::clamp(int((ux - ox) * inv_c + 0.5f), 1, G - 2);
    int iy = std::clamp(int((uy - oy) * inv_c + 0.5f), 1, G - 2);
    int iz = std::clamp(int((uz - oz) * inv_c + 0.5f), 1, G - 2);
    fx = -(rho[gidx(ix + 1, iy, iz)] - rho[gidx(ix - 1, iy, iz)]);
    fy = -(rho[gidx(ix, iy + 1, iz)] - rho[gidx(ix, iy - 1, iz)]);
    fz = -(rho[gidx(ix, iy, iz + 1)] - rho[gidx(ix, iy, iz - 1)]);
  }

  // 3x3 대칭 무대각합 헤시안 텐서(젤도비치 기조력 텐서 근사): S = ∇∇P - (tr∇∇P / 3) I
  // 등방성 매듭(S≈0)에서는 온전한 압력을 유지해 점 붕괴를 막고, 필라멘트·벽에서는 단면 팽창을 줄이고
  // 능선 방향 흐름을 키워 구름이 우주망 구조로 분화하게 만든다.
  // 단위 프로베니우스 노름 무대각합 3x3 행렬의 최소 고유값은 -sqrt(2/3)≈-0.8165 이므로
  // gamma <= 0.72 일 때 (I + gamma * S / (||S||_F + eps)) 는 전 공간에서 항상 양의 정부호(안정!)다.
  inline void query_tensor_force(float ux, float uy, float uz, float& fx, float& fy, float& fz,
                                 float gamma = 0.72f, float eps = 0.12f,
                                 float* out_snorm = nullptr) const {
    int ix = std::clamp(int((ux - ox) * inv_c + 0.5f), 1, G - 2);
    int iy = std::clamp(int((uy - oy) * inv_c + 0.5f), 1, G - 2);
    int iz = std::clamp(int((uz - oz) * inv_c + 0.5f), 1, G - 2);
    const float p0 = rho[gidx(ix, iy, iz)];
    const float pxp = rho[gidx(ix + 1, iy, iz)], pxm = rho[gidx(ix - 1, iy, iz)];
    const float pyp = rho[gidx(ix, iy + 1, iz)], pym = rho[gidx(ix, iy - 1, iz)];
    const float pzp = rho[gidx(ix, iy, iz + 1)], pzm = rho[gidx(ix, iy, iz - 1)];
    const float gx = -(pxp - pxm), gy = -(pyp - pym), gz = -(pzp - pzm);

    const float hxx = pxp - 2.0f * p0 + pxm;
    const float hyy = pyp - 2.0f * p0 + pym;
    const float hzz = pzp - 2.0f * p0 + pzm;
    const float hxy = 0.25f * (rho[gidx(ix + 1, iy + 1, iz)] - rho[gidx(ix + 1, iy - 1, iz)] -
                               rho[gidx(ix - 1, iy + 1, iz)] + rho[gidx(ix - 1, iy - 1, iz)]);
    const float hxz = 0.25f * (rho[gidx(ix + 1, iy, iz + 1)] - rho[gidx(ix + 1, iy, iz - 1)] -
                               rho[gidx(ix - 1, iy, iz + 1)] + rho[gidx(ix - 1, iy, iz - 1)]);
    const float hyz = 0.25f * (rho[gidx(ix, iy + 1, iz + 1)] - rho[gidx(ix, iy + 1, iz - 1)] -
                               rho[gidx(ix, iy - 1, iz + 1)] + rho[gidx(ix, iy - 1, iz - 1)]);

    const float tr3 = (hxx + hyy + hzz) * (1.0f / 3.0f);
    const float sxx = hxx - tr3, syy = hyy - tr3, szz = hzz - tr3;
    const float snorm = std::sqrt(sxx * sxx + syy * syy + szz * szz +
                                  2.0f * (hxy * hxy + hxz * hxz + hyz * hyz));
    if (out_snorm) *out_snorm = snorm;
    const float w = gamma / (snorm + eps);
    fx = gx + w * (sxx * gx + hxy * gy + hxz * gz);
    fy = gy + w * (hxy * gx + syy * gy + hyz * gz);
    fz = gz + w * (hxz * gx + hyz * gy + szz * gz);
  }
};

// === 2b) 게임식 근거리 Spatial Hash Grid (비어 있는 보이드 메모리 0 B!) ===
struct SpatialHash3D {
  static constexpr int NB = H_N * H_N * H_N;
  std::vector<int32_t> head;
  std::vector<int32_t> next;
  float ox = 0, oy = 0, oz = 0, inv_c = 1.0f, h_rad = 10.0f;

  SpatialHash3D() : head(NB, -1) {}

  static inline int bidx(int ix, int iy, int iz) { return (iz * H_N + iy) * H_N + ix; }

  void build(uint32_t N, const std::vector<uint32_t>& active, const std::vector<float>& x,
             const std::vector<float>& y, const std::vector<float>& z, float cell_sz) {
    if (next.size() < N) next.assign(N, -1);
    std::fill(head.begin(), head.end(), -1);
    float mn_x = 1e30f, mx_x = -1e30f, mn_y = 1e30f, mx_y = -1e30f, mn_z = 1e30f, mx_z = -1e30f;
    for (uint32_t u : active) {
      mn_x = std::min(mn_x, x[u]); mx_x = std::max(mx_x, x[u]);
      mn_y = std::min(mn_y, y[u]); mx_y = std::max(mx_y, y[u]);
      mn_z = std::min(mn_z, z[u]); mx_z = std::max(mx_z, z[u]);
    }
    float span = std::max({mx_x - mn_x, mx_y - mn_y, mx_z - mn_z}) * 1.08f + 16.0f;
    float eff_c = std::max(cell_sz, span / float(H_N - 2));
    h_rad = eff_c;
    inv_c = 1.0f / eff_c;
    ox = 0.5f * (mn_x + mx_x) - eff_c * (H_N * 0.5f);
    oy = 0.5f * (mn_y + mx_y) - eff_c * (H_N * 0.5f);
    oz = 0.5f * (mn_z + mx_z) - eff_c * (H_N * 0.5f);

    for (uint32_t u : active) {
      int ix = std::clamp(int((x[u] - ox) * inv_c), 1, H_N - 2);
      int iy = std::clamp(int((y[u] - oy) * inv_c), 1, H_N - 2);
      int iz = std::clamp(int((z[u] - oz) * inv_c), 1, H_N - 2);
      int b = bidx(ix, iy, iz);
      next[u] = head[b];
      head[b] = int32_t(u);
    }
  }

  inline void query_force(uint32_t u, const std::vector<float>& x, const std::vector<float>& y,
                          const std::vector<float>& z, const std::vector<float>& mass,
                          float& fx, float& fy, float& fz) const {
    float ux = x[u], uy = y[u], uz = z[u];
    int ix = std::clamp(int((ux - ox) * inv_c), 1, H_N - 2);
    int iy = std::clamp(int((uy - oy) * inv_c), 1, H_N - 2);
    int iz = std::clamp(int((uz - oz) * inv_c), 1, H_N - 2);
    float r2_lim = h_rad * h_rad;
    float sx = 0, sy = 0, sz = 0;
    int visited = 0;
    // 인접 3x3x3 셀만 탐색 (허브 과밀 시 최대 48개 샘플링으로 스파이크 방지!)
    for (int dz = -1; dz <= 1; ++dz) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          int cur = head[bidx(ix + dx, iy + dy, iz + dz)];
          while (cur >= 0) {
            uint32_t v = uint32_t(cur);
            cur = next[cur];
            if (v == u) continue;
            float rx = ux - x[v], ry = uy - y[v], rz = uz - z[v];
            float d2 = rx * rx + ry * ry + rz * rz;
            if (d2 > r2_lim || d2 < 1e-6f) continue;
            float d = std::sqrt(d2);
            float env = 1.0f - d / h_rad;
            // d->0에서 급붕괴(바늘 수축)를 막고 d=h_rad에서 0으로 수렴하는 유한 근거리 척력
            float w = (mass[v] * env * env) / (d + 4.0f);
            sx += rx * w; sy += ry * w; sz += rz * w;
            if (++visited >= 32) { fx = sx; fy = sy; fz = sz; return; }
          }
        }
      }
    }
    fx = sx; fy = sy; fz = sz;
  }
};

// === 3) Fibonacci Sphere 단위구 방향 생성 (GJK Support(u) 코시 평균 폭!) ===
static std::vector<std::array<float, 3>> make_fibonacci_sphere(int M) {
  std::vector<std::array<float, 3>> dirs(M);
  const double ga = PI * (3.0 - std::sqrt(5.0));
  for (int i = 0; i < M; ++i) {
    double y = 1.0 - (double(i) / std::max(1, M - 1)) * 2.0;
    double r = std::sqrt(std::max(0.0, 1.0 - y * y));
    double theta = ga * i;
    dirs[i] = {float(std::cos(theta) * r), float(y), float(std::sin(theta) * r)};
  }
  return dirs;
}

// === 4) 결정론적 3D 초기 시드: H D_e^-1 H^T 상위 비자명 고유벡터 (v_2, v_3, v_4) ===
static uint32_t compute_eigen_seed_3d(uint32_t N, const std::vector<uint64_t>& offsets,
                                      const std::vector<uint32_t>& adj,
                                      const std::vector<std::vector<uint32_t>>& events,
                                      std::vector<uint8_t>& in_gc, std::vector<float>& ox,
                                      std::vector<float>& oy, std::vector<float>& oz) {
  std::vector<int> comp(N, -1);
  std::vector<uint32_t> csz;
  int cid = 0;
  for (uint32_t s = 0; s < N; ++s) {
    if (comp[s] != -1 || offsets[s + 1] == offsets[s]) continue;
    std::queue<uint32_t> q;
    q.push(s); comp[s] = cid; uint32_t sz = 0;
    while (!q.empty()) {
      uint32_t u = q.front(); q.pop(); sz++;
      for (uint64_t p = offsets[u]; p < offsets[u + 1]; ++p) {
        if (comp[adj[p]] == -1) { comp[adj[p]] = cid; q.push(adj[p]); }
      }
    }
    csz.push_back(sz); cid++;
  }
  in_gc.assign(N, 0); ox.assign(N, 0); oy.assign(N, 0); oz.assign(N, 0);
  if (csz.empty()) return 0;
  int gc = int(std::max_element(csz.begin(), csz.end()) - csz.begin());
  std::vector<uint32_t> gc_ids;
  for (uint32_t i = 0; i < N; ++i)
    if (comp[i] == gc) { gc_ids.push_back(i); in_gc[i] = 1; }

  std::vector<double> dtot(N, 0), dsqrt(N, 0), inv_d(N, 0);
  for (uint32_t u : gc_ids) dtot[u] = double(offsets[u + 1] - offsets[u]);
  for (const auto& ev : events)
    for (uint32_t u : ev)
      if (in_gc[u]) dtot[u] += 1.0;
  double dn = 0;
  for (uint32_t u : gc_ids) {
    dsqrt[u] = std::sqrt(std::max(1.0, dtot[u]));
    inv_d[u] = 1.0 / dsqrt[u];
    dn += dsqrt[u] * dsqrt[u];
  }

  std::vector<double> V[3] = {std::vector<double>(N, 0), std::vector<double>(N, 0),
                              std::vector<double>(N, 0)};
  std::vector<double> W[3] = {std::vector<double>(N, 0), std::vector<double>(N, 0),
                              std::vector<double>(N, 0)};
  for (uint32_t u : gc_ids) {
    V[0][u] = std::sin(double(u + 1) * 1.1379);
    V[1][u] = std::cos(double(u + 1) * 2.4193);
    V[2][u] = std::sin(double(u + 1) * 3.7131 + 0.5);
  }
  auto gs = [&]() {
    for (int k = 0; k < 3; ++k) {
      double dot0 = 0;
      for (uint32_t u : gc_ids) dot0 += V[k][u] * dsqrt[u];
      double c0 = dot0 / std::max(1e-12, dn);
      for (uint32_t u : gc_ids) V[k][u] -= c0 * dsqrt[u];
      for (int j = 0; j < k; ++j) {
        double dj = 0;
        for (uint32_t u : gc_ids) dj += V[k][u] * V[j][u];
        for (uint32_t u : gc_ids) V[k][u] -= dj * V[j][u];
      }
      double n2 = 0;
      for (uint32_t u : gc_ids) n2 += V[k][u] * V[k][u];
      double inv = 1.0 / std::sqrt(std::max(1e-24, n2));
      for (uint32_t u : gc_ids) V[k][u] *= inv;
    }
  };
  gs();
  std::vector<double> xv(N, 0);
  const int iters = (N > 300000) ? 55 : 85;
  for (int it = 0; it < iters; ++it) {
    for (int k = 0; k < 3; ++k) {
      for (uint32_t u : gc_ids) xv[u] = V[k][u] * inv_d[u];
      for (uint32_t u : gc_ids) W[k][u] = 0;
      for (uint32_t u : gc_ids) {
        double s = 0;
        for (uint64_t p = offsets[u]; p < offsets[u + 1]; ++p) s += xv[adj[p]];
        W[k][u] += s;
      }
      for (const auto& ev : events) {
        double sx = 0; int cnt = 0;
        for (uint32_t u : ev) if (in_gc[u]) { sx += xv[u]; cnt++; }
        if (cnt < 2) continue;
        double ik = 1.0 / double(cnt - 1);
        for (uint32_t u : ev) if (in_gc[u]) W[k][u] += (sx - xv[u]) * ik;
      }
      for (uint32_t u : gc_ids) V[k][u] = 0.5 * (V[k][u] + W[k][u] * inv_d[u]);
    }
    gs();
  }
  std::vector<float> rs; rs.reserve(gc_ids.size());
  for (uint32_t u : gc_ids) {
    ox[u] = float(V[0][u] * inv_d[u]);
    oy[u] = float(V[1][u] * inv_d[u]);
    oz[u] = float(V[2][u] * inv_d[u]);
    rs.push_back(std::sqrt(ox[u] * ox[u] + oy[u] * oy[u] + oz[u] * oz[u]));
  }
  std::sort(rs.begin(), rs.end());
  float sc = 320.0f / std::max(1e-9f, rs[size_t(rs.size() * 0.95)]);
  for (uint32_t u : gc_ids) {
    float x0 = ox[u] * sc, y0 = oy[u] * sc, z0 = oz[u] * sc;
    float r = std::sqrt(x0 * x0 + y0 * y0 + z0 * z0);
    if (r > 320.0f) {
      float nr = 320.0f + 100.0f * std::tanh((r - 320.0f) / 100.0f);
      float s = nr / r;
      ox[u] = x0 * s; oy[u] = y0 * s; oz[u] = z0 * s;
    } else {
      ox[u] = x0; oy[u] = y0; oz[u] = z0;
    }
  }
  return uint32_t(gc_ids.size());
}

// === 4b) 2계층 MERA + Disentangler + Morton3D gap-varint 고속 솔버 ("mera2" 모드) ===
//   - 외부 라벨(Louvain/dom/sf) 0% · 단일 빅뱅(R₃ 준난수 등방 구면) · 멀티시드 선별 0회!
//   - 단일 보존 화학퍼텐셜 μ(X) · 대칭 작용-반작용을 L1/L0 전 스케일에서 동일하게 적용
//   - L0(전체 연결) -> L1(~1/4 축약 + 무편향 간선 희소화) 2계층만 사용해 3D 볼륨과 분리도를 동시에 유지
//   - L0 진입 시 Morton3D Z-order 재정렬 + LEB128 gap-varint 레지스터 즉석 디코딩(RAM ~2.5배 절감!)
namespace mera2 {

static inline float pair_hash01(uint32_t a, uint32_t b, uint32_t seed) {
  if (a > b) std::swap(a, b);
  uint64_t h = (uint64_t(a) * 0x9E3779B97F4A7C15ULL) ^ (uint64_t(b) * 0xBF58476D1CE4E5B9ULL) ^ seed;
  h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ULL;
  h ^= h >> 27; h *= 0x94D049BB133111EBULL;
  h ^= h >> 31;
  return float(double(h & 0xFFFFFFULL) / double(0x1000000ULL));
}

static inline void put_uv(std::vector<uint8_t>& out, uint32_t v) {
  while (v >= 0x80u) { out.push_back(uint8_t((v & 0x7Fu) | 0x80u)); v >>= 7; }
  out.push_back(uint8_t(v));
}
static inline uint32_t get_uv(const uint8_t*& p) {
  uint32_t b = *p++;
  if (b < 0x80u) return b;
  uint32_t res = b & 0x7Fu;
  int shift = 7;
  do { b = *p++; res |= (b & 0x7Fu) << shift; shift += 7; } while (b >= 0x80u);
  return res;
}
static inline uint32_t zigzag(int64_t x) {
  return uint32_t((uint64_t(x) << 1) ^ uint64_t(x >> 63));
}
static inline int64_t unzigzag(uint32_t z) {
  return int64_t(z >> 1) ^ -int64_t(z & 1u);
}

static inline uint32_t part1by2(uint32_t x) {
  x &= 0x000003ffu;
  x = (x ^ (x << 16)) & 0xff0000ffu;
  x = (x ^ (x << 8)) & 0x0300f00fu;
  x = (x ^ (x << 4)) & 0x030c30c3u;
  x = (x ^ (x << 2)) & 0x09249249u;
  return x;
}

template <typename Fn>
static void pfor_m(size_t n, int nt, Fn&& fn) {
  if (n == 0) return;
  size_t chunk = (n + size_t(nt) - 1) / size_t(nt);
  std::vector<std::thread> pool;
  pool.reserve(nt);
  for (int t = 0; t < nt; ++t) {
    size_t s = size_t(t) * chunk, e = std::min(n, s + chunk);
    if (s >= e) break;
    pool.emplace_back([&, s, e]() {
      for (size_t i = s; i < e; ++i) fn(i);
    });
  }
  for (auto& th : pool) th.join();
}

struct Level {
  uint32_t N = 0;
  std::vector<uint64_t> off;
  std::vector<uint32_t> adj;
  std::vector<float> ew, mass, cond;
  std::vector<std::vector<uint32_t>> events;
  std::vector<float> ev_w;
  std::vector<uint32_t> parent;
  bool is_unit_w = false;
  bool use_gap = false;
  std::vector<uint64_t> goff;
  std::vector<uint8_t> gdata;
};

struct Push { uint32_t imin, imax; float fx, fy, fz; };

// 허브 독식을 막는 정규화 전도도 매칭 (w_uv / sqrt(m_u * m_v))
static std::vector<uint32_t> heavy_edge_match(const Level& lv, uint32_t& out_nc, uint32_t seed) {
  std::vector<uint32_t> ord(lv.N);
  std::iota(ord.begin(), ord.end(), 0);
  std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
    if (lv.mass[a] != lv.mass[b]) return lv.mass[a] < lv.mass[b];
    return ((a ^ seed) * 2654435761u) < ((b ^ seed) * 2654435761u);
  });
  std::vector<uint32_t> map(lv.N, UINT32_MAX);
  uint32_t nc = 0;
  for (uint32_t u : ord) {
    if (map[u] != UINT32_MAX) continue;
    uint32_t best = UINT32_MAX;
    float best_sc = -1.0f;
    float inv_smu = 1.0f / std::sqrt(std::max(1.0f, lv.mass[u]));
    for (uint64_t p = lv.off[u]; p < lv.off[u + 1]; ++p) {
      uint32_t v = lv.adj[p];
      if (v == u || map[v] != UINT32_MAX) continue;
      float w = lv.is_unit_w ? std::sqrt(lv.cond[u] * lv.cond[v]) : lv.ew[p];
      float sc = w * inv_smu / std::sqrt(std::max(1.0f, lv.mass[v]));
      if (sc > best_sc) { best_sc = sc; best = v; }
    }
    uint32_t cid = nc++;
    map[u] = cid;
    if (best != UINT32_MAX) map[best] = cid;
  }
  out_nc = nc;
  return map;
}

// Disentangler: 스몰월드 간선 팽창을 막는 대칭 무편향 중요도 희소화 (E[w'] = w 보존!)
static void disentangle_edges(Level& lv, float k_cap, int nt, uint32_t seed) {
  if (k_cap <= 0.0f) return;
  const uint32_t N = lv.N;
  std::vector<double> wsum(N, 0.0);
  std::vector<uint32_t> best_nbr(N, UINT32_MAX);
  pfor_m(N, nt, [&](size_t ui) {
    uint32_t u = uint32_t(ui);
    double ws = 0.0; float bw = -1.0f; uint32_t bn = UINT32_MAX;
    for (uint64_t p = lv.off[u]; p < lv.off[u + 1]; ++p) {
      float w = lv.ew[p]; ws += w;
      if (w > bw) { bw = w; bn = lv.adj[p]; }
    }
    wsum[u] = std::max(1e-6, ws);
    best_nbr[u] = bn;
  });
  std::vector<std::vector<std::pair<uint32_t, float>>> rows(N);
  pfor_m(N, nt, [&](size_t ui) {
    uint32_t u = uint32_t(ui);
    uint64_t s = lv.off[u], e = lv.off[u + 1];
    auto& dst = rows[u];
    dst.reserve(size_t(std::min<uint64_t>(e - s, uint64_t(k_cap * 3.0f + 4.0f))));
    for (uint64_t p = s; p < e; ++p) {
      uint32_t v = lv.adj[p]; float w = lv.ew[p];
      bool force = (best_nbr[u] == v || best_nbr[v] == u);
      float prob = force ? 1.0f
                         : std::min(1.0f, k_cap * float(std::max(w / wsum[u], w / wsum[v])));
      if (force || pair_hash01(u, v, seed) < prob) dst.push_back({v, w / std::max(1e-4f, prob)});
    }
  });
  lv.off.assign(N + 1, 0);
  uint64_t tot = 0;
  for (uint32_t u = 0; u < N; ++u) { lv.off[u] = tot; tot += rows[u].size(); }
  lv.off[N] = tot;
  lv.adj.resize(tot); lv.ew.resize(tot);
  pfor_m(N, nt, [&](size_t ui) {
    uint64_t p = lv.off[ui];
    for (const auto& pr : rows[ui]) { lv.adj[p] = pr.first; lv.ew[p] = pr.second; p++; }
  });
}

static Level coarsen_l1(Level& fine, float er_pair_norm, int rounds, int nt, uint32_t seed,
                        float k_cap) {
  std::vector<uint32_t> cur_map(fine.N);
  std::iota(cur_map.begin(), cur_map.end(), 0);
  Level cur_proxy;
  const Level* src = &fine;
  uint32_t cur_n = fine.N;
  auto build_map = [&](const Level& in, const std::vector<uint32_t>& mp, uint32_t nc,
                       bool with_events) -> Level {
    Level out;
    out.N = nc;
    out.mass.assign(nc, 0.0f); out.cond.assign(nc, 0.0f);
    std::vector<float> csum(nc, 0.0f);
    for (uint32_t u = 0; u < in.N; ++u) {
      uint32_t c = mp[u];
      out.mass[c] += in.mass[u]; csum[c] += in.cond[u] * in.mass[u];
    }
    for (uint32_t c = 0; c < nc; ++c) out.cond[c] = csum[c] / std::max(1.0f, out.mass[c]);
    std::vector<std::vector<uint32_t>> members(nc);
    for (uint32_t u = 0; u < in.N; ++u) members[mp[u]].push_back(u);
    std::vector<std::vector<std::pair<uint32_t, float>>> rows(nc);
    pfor_m(nc, nt, [&](size_t ci) {
      uint32_t c = uint32_t(ci);
      std::vector<std::pair<uint32_t, float>> tmp;
      for (uint32_t u : members[c]) {
        for (uint64_t p = in.off[u]; p < in.off[u + 1]; ++p) {
          uint32_t v = in.adj[p], cv = mp[v];
          if (cv == c) continue;
          float w = in.is_unit_w ? (er_pair_norm * std::sqrt(in.cond[u] * in.cond[v])) : in.ew[p];
          tmp.push_back({cv, w});
        }
      }
      if (tmp.empty()) return;
      std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      auto& dst = rows[c]; dst.reserve(tmp.size());
      uint32_t prev = tmp[0].first; float wsum = tmp[0].second;
      for (size_t k = 1; k < tmp.size(); ++k) {
        if (tmp[k].first == prev) wsum += tmp[k].second;
        else { dst.push_back({prev, wsum}); prev = tmp[k].first; wsum = tmp[k].second; }
      }
      dst.push_back({prev, wsum});
    });
    out.off.assign(nc + 1, 0);
    uint64_t tot = 0;
    for (uint32_t c = 0; c < nc; ++c) { out.off[c] = tot; tot += rows[c].size(); }
    out.off[nc] = tot;
    out.adj.resize(tot); out.ew.resize(tot);
    pfor_m(nc, nt, [&](size_t ci) {
      uint64_t p = out.off[ci];
      for (const auto& pr : rows[ci]) { out.adj[p] = pr.first; out.ew[p] = pr.second; p++; }
    });
    if (with_events) {
      float ratio = std::clamp(float(nc) / std::max(1.0f, float(fine.N)), 0.125f, 1.0f);
      float inv_p = 1.0f / ratio;
      out.events.reserve(size_t(in.events.size() * ratio) + 64);
      out.ev_w.reserve(size_t(in.events.size() * ratio) + 64);
      std::vector<uint32_t> tmp;
      for (size_t i = 0; i < in.events.size(); ++i) {
        if (pair_hash01(uint32_t(i), uint32_t(in.events[i].size()), seed ^ 0x9e37u) >= ratio) continue;
        tmp.clear();
        for (uint32_t u : in.events[i]) tmp.push_back(mp[u]);
        std::sort(tmp.begin(), tmp.end());
        tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
        if (tmp.size() >= 2) { out.events.push_back(tmp); out.ev_w.push_back(in.ev_w[i] * inv_p); }
      }
    }
    return out;
  };
  for (int r = 0; r < rounds; ++r) {
    uint32_t nc = 0;
    auto mp = heavy_edge_match(*src, nc, seed + uint32_t(r * 977));
    if (r == 0) { for (uint32_t u = 0; u < fine.N; ++u) cur_map[u] = mp[u]; }
    else { for (uint32_t u = 0; u < fine.N; ++u) cur_map[u] = mp[cur_map[u]]; }
    cur_n = nc;
    if (r + 1 < rounds) { cur_proxy = build_map(*src, mp, nc, false); src = &cur_proxy; }
  }
  fine.parent = std::move(cur_map);
  Level out = build_map(fine, fine.parent, cur_n, true);
  disentangle_edges(out, k_cap, nt, seed ^ 0x51a7u);
  return out;
}

static void run_level(const Level& lv, float er_pair_norm, int iters, int p2_end, int p_trans,
                      bool fixed_p1, float k_hull, float gamma_var, float lambda_var, double m_tot,
                      int nt, FarFft3D& far_fft, DensityPressure64& dpress,
                      const std::vector<std::array<float, 3>>& fib_dirs,
                      std::vector<float>& x, std::vector<float>& y, std::vector<float>& z,
                      std::vector<float>& vx, std::vector<float>& vy, std::vector<float>& vz,
                      std::vector<float>& tau_u) {
  const uint32_t N = lv.N;
  const float ref_cell = 45.0f, k_far = float(360.0 / std::max(1000.0, m_tot)), k_press = 9.5f;
  std::vector<uint32_t> all_ids(N);
  std::iota(all_ids.begin(), all_ids.end(), 0);
  std::vector<float> hfx(N, 0), hfy(N, 0), hfz(N, 0);
  struct Sym3 { float xx, yy, zz, xy, xz, yz; };
  // 동일 스텝(t) 대칭 반작용(δτ_v/δx_u) 압축 벡터: q_v = m_v·k_var·(d̄·r̂/W_v, (1-r)/W_v) (16 B/노드)
  struct Vec4 { float qx, qy, qz, c; };
  // 완전 대칭 3차 텐서 A_{l,pq} = (1/W) Σ w d̂_l d̂_p d̂_q (10 고유 성분: 추가 엣지 패스 0회로 Γ̃(v_mid, v_mid) 정확 평가)
  struct Sym3R3 { float xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz; };
  // 1차 자기 전변분(δτ̄/δx_u) + 3×3 대칭 장력 텐서 T_u + 동일 스텝 q_cur / 이웃 반작용 버퍼
  std::vector<float> gtaux(N, 0), gtauy(N, 0), gtauz(N, 0);
  std::vector<float> sym_fx(N, 0), sym_fy(N, 0), sym_fz(N, 0);
  std::vector<float> k_var_arr(N, 0);
  // 부피 보존 리만 계량 G̃_u = det(G_u)^{-1/3} G_u의 축약 크리스토펠 항 Γ̃^k_{ij} v^i v^j 버퍼
  std::vector<float> cvx(N, 0), cvy(N, 0), cvz(N, 0);
  std::vector<float> glpx(N, 0), glpy(N, 0), glpz(N, 0);
  std::vector<Sym3> Gi_arr(N, {1, 1, 1, 0, 0, 0});
  std::vector<Sym3R3> A10_arr(N, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
  std::vector<float> rbx(N, 0), rby(N, 0), rbz(N, 0);
  double sum_cr = 0.0, sum_ar = 0.0, sum_fpres = 0.0, fp_cnt = 0.0;
  float max_cr = 0.0f;
  std::vector<Vec4> q_cur(N, {0, 0, 0, 0});
  std::vector<float> agx_far, agy_far, agz_far, psi_tidal;
  std::vector<float> accx(N, 0), accy(N, 0), accz(N, 0);
  std::vector<Sym3> T_arr(N, {0, 0, 0, 0, 0, 0});
  std::vector<std::vector<Push>> tpush(nt);
  const uint8_t* gbase = lv.use_gap ? lv.gdata.data() : nullptr;
  float max_kvar_seen = 0.0f, max_gl_seen = 0.0f, max_spd_seen = 0.0f;
  float min_vd = 1e9f, max_vd = 0.0f, min_dt = 1e9f, max_dt = 0.0f;

  for (int step = 0; step < iters; ++step) {
    float ox = 0, oy = 0, oz = 0, fcell = 1;
    far_fft.compute(all_ids, x, y, z, lv.mass, ox, oy, oz, fcell);
    float hb = 0.0f;
    if (!fixed_p1) {
      hb = (step < p2_end) ? 1.0f
                           : ((step < p2_end + p_trans) ? (1.0f - float(step - p2_end) / float(p_trans)) : 0.0f);
    }

    // 1패스: 현재 위치 x(t) 기준 스프링 힘·τ_u(t)·자기 전변분(δτ_u/δx_u)·응력 텐서 T_u(t)·정규화 q_cur(t) 산출
    // (gl > 2.0f 각미분 클램프 없이 순수 해석적 미분 사용, 루프 내부 누적 합은 float64 정밀도 유지)
    std::vector<float> t_mgl(nt, 0.0f);
    {
      const uint32_t ch = (N + uint32_t(nt) - 1u) / uint32_t(nt);
      std::vector<std::thread> pool;
      for (int t = 0; t < nt; ++t) {
        uint32_t s0 = uint32_t(t) * ch, e0 = std::min(N, s0 + ch);
        if (s0 >= e0) continue;
        pool.emplace_back([&, t, s0, e0]() {
          float lmgl = 0.0f;
          for (uint32_t u = s0; u < e0; ++u) {
            float ux = x[u], uy = y[u], uz = z[u], cu = lv.cond[u];
            float vux = vx[u], vuy = vy[u], vuz = vz[u];
            float v2 = vux * vux + vuy * vuy + vuz * vuz;
            double sx = 0, sy = 0, sz = 0, wsum = 0, rux = 0, ruy = 0, ruz = 0, dsum = 0;
            float mxx = 0, myy = 0, mzz = 0, mxy = 0, mxz = 0, myz = 0;
            float txx = 0, tyy = 0, tzz = 0, txy = 0, txz = 0, tyz = 0;
            float lc0 = 0, lc1 = 0, lc2 = 0;
            Sym3R3 a10{0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            if (lv.use_gap) {
              uint64_t gs = lv.goff[u], ge = lv.goff[u + 1];
              if (gs == ge) {
                hfx[u] = hfy[u] = hfz[u] = gtaux[u] = gtauy[u] = gtauz[u] = 0;
                T_arr[u] = {0, 0, 0, 0, 0, 0};
                q_cur[u] = {0, 0, 0, 0};
                cvx[u] = cvy[u] = cvz[u] = 0.0f;
                rbx[u] = rby[u] = rbz[u] = 0.0f;
                A10_arr[u] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
                continue;
              }
              const uint8_t* p = gbase + gs; const uint8_t* end = gbase + ge;
              uint32_t v = uint32_t(int64_t(u) + unzigzag(get_uv(p)));
              while (true) {
                float dx = x[v] - ux, dy = y[v] - uy, dz = z[v] - uz;
                float d = std::sqrt(dx * dx + dy * dy + dz * dz + 1.0f);
                float iw = er_pair_norm * std::sqrt(cu * lv.cond[v]);
                float id = 1.0f / d;
                float fmag = (k_hull * iw) * id;
                sx += dx * fmag; sy += dy * fmag; sz += dz * fmag;
                float dhx = dx * id, dhy = dy * id, dhz = dz * id;
                float wi = iw * id, wd = iw * d;
                float hxx = dhx * dhx, hyy = dhy * dhy, hzz = dhz * dhz;
                float hxy = dhx * dhy, hxz = dhx * dhz, hyz = dhy * dhz;
                wsum += iw; rux += iw * dhx; ruy += iw * dhy; ruz += iw * dhz; dsum += wd;
                mxx += wi * (1.0f - hxx); myy += wi * (1.0f - hyy); mzz += wi * (1.0f - hzz);
                mxy -= wi * hxy; mxz -= wi * hxz; myz -= wi * hyz;
                txx += wd * hxx; tyy += wd * hyy; tzz += wd * hzz;
                txy += wd * hxy; txz += wd * hxz; tyz += wd * hyz;
                // (2 A_l - B_l) = (1/W) Σ w (s² - 2|v|²) d̂_l (27개 텐서 저장 없이 3개 스칼라로 축약!)
                float sv = vux * dhx + vuy * dhy + vuz * dhz;
                float cf = iw * (sv * sv - 2.0f * v2);
                lc0 += cf * dhx; lc1 += cf * dhy; lc2 += cf * dhz;
                a10.xxx += iw * hxx * dhx; a10.xxy += iw * hxx * dhy; a10.xxz += iw * hxx * dhz;
                a10.xyy += iw * dhx * hyy; a10.xyz += iw * dhx * hyz; a10.xzz += iw * dhx * hzz;
                a10.yyy += iw * hyy * dhy; a10.yyz += iw * hyy * dhz; a10.yzz += iw * dhy * hzz;
                a10.zzz += iw * hzz * dhz;
                if (p >= end) break;
                v += get_uv(p) + 1u;
              }
            } else {
              for (uint64_t p = lv.off[u]; p < lv.off[u + 1]; ++p) {
                uint32_t v = lv.adj[p];
                float dx = x[v] - ux, dy = y[v] - uy, dz = z[v] - uz;
                float d = std::sqrt(dx * dx + dy * dy + dz * dz + 1.0f);
                float iw = lv.is_unit_w ? (er_pair_norm * std::sqrt(cu * lv.cond[v])) : lv.ew[p];
                float shape = (hb > 0.0f) ? ((1.0f - hb) + hb * (d / 160.0f)) : 1.0f;
                float id = 1.0f / d;
                float fmag = (k_hull * iw * shape) * id;
                sx += dx * fmag; sy += dy * fmag; sz += dz * fmag;
                float dhx = dx * id, dhy = dy * id, dhz = dz * id;
                float wi = iw * id, wd = iw * d;
                float hxx = dhx * dhx, hyy = dhy * dhy, hzz = dhz * dhz;
                float hxy = dhx * dhy, hxz = dhx * dhz, hyz = dhy * dhz;
                wsum += iw; rux += iw * dhx; ruy += iw * dhy; ruz += iw * dhz; dsum += wd;
                mxx += wi * (1.0f - hxx); myy += wi * (1.0f - hyy); mzz += wi * (1.0f - hzz);
                mxy -= wi * hxy; mxz -= wi * hxz; myz -= wi * hyz;
                txx += wd * hxx; tyy += wd * hyy; tzz += wd * hzz;
                txy += wd * hxy; txz += wd * hxz; tyz += wd * hyz;
                float sv = vux * dhx + vuy * dhy + vuz * dhz;
                float cf = iw * (sv * sv - 2.0f * v2);
                lc0 += cf * dhx; lc1 += cf * dhy; lc2 += cf * dhz;
                a10.xxx += iw * hxx * dhx; a10.xxy += iw * hxx * dhy; a10.xxz += iw * hxx * dhz;
                a10.xyy += iw * dhx * hyy; a10.xyz += iw * dhx * hyz; a10.xzz += iw * dhx * hzz;
                a10.yyy += iw * hyy * dhy; a10.yyz += iw * hyy * dhz; a10.yzz += iw * dhy * hzz;
                a10.zzz += iw * hzz * dhz;
              }
            }
            hfx[u] = float(sx); hfy[u] = float(sy); hfz[u] = float(sz);
            if (wsum <= 1e-6) {
              gtaux[u] = gtauy[u] = gtauz[u] = 0.0f;
              T_arr[u] = {0, 0, 0, 0, 0, 0};
              q_cur[u] = {0, 0, 0, 0};
              cvx[u] = cvy[u] = cvz[u] = 0.0f;
              rbx[u] = rby[u] = rbz[u] = 0.0f;
              A10_arr[u] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
              continue;
            }
            double iw_d = 1.0 / wsum;
            float iw = float(iw_d);
            float rx = float(rux * iw_d), ry = float(ruy * iw_d), rz = float(ruz * iw_d);
            float rl = std::sqrt(rx * rx + ry * ry + rz * rz);
            float dbar = float(dsum * iw_d);
            tau_u[u] = std::max(0.0f, 1.0f - rl) * dbar;
            float gpx = 0.0f, gpy = 0.0f, gpz = 0.0f;
            if (rl > 1e-5f) {
              float ir = 1.0f / rl;
              float rhx = rx * ir, rhy = ry * ir, rhz = rz * ir;
              gpx = (mxx * rhx + mxy * rhy + mxz * rhz) * (iw * dbar);
              gpy = (mxy * rhx + myy * rhy + myz * rhz) * (iw * dbar);
              gpz = (mxz * rhx + myz * rhy + mzz * rhz) * (iw * dbar);
              float gl = std::sqrt(gpx * gpx + gpy * gpy + gpz * gpz);
              if (gl > lmgl) lmgl = gl;
            }
            float one_m_r = std::max(0.0f, 1.0f - rl);
            gtaux[u] = gpx - one_m_r * rx;
            gtauy[u] = gpy - one_m_r * ry;
            gtauz[u] = gpz - one_m_r * rz;
            T_arr[u] = {txx * iw, tyy * iw, tzz * iw, txy * iw, txz * iw, tyz * iw};
            cvx[u] = lc0 * iw; cvy[u] = lc1 * iw; cvz[u] = lc2 * iw;
            rbx[u] = rx; rby[u] = ry; rbz[u] = rz;
            A10_arr[u] = {a10.xxx * iw, a10.xxy * iw, a10.xxz * iw, a10.xyy * iw, a10.xyz * iw,
                          a10.xzz * iw, a10.yyy * iw, a10.yyz * iw, a10.yzz * iw, a10.zzz * iw};
            if (rl > 1e-5f) {
              float s_q = iw * dbar / rl;
              q_cur[u] = {rx * s_q, ry * s_q, rz * s_q, one_m_r * iw};
            } else {
              q_cur[u] = {0.0f, 0.0f, 0.0f, one_m_r * iw};
            }
          }
          t_mgl[t] = lmgl;
        });
      }
      for (auto& th : pool) th.join();
      for (int t = 0; t < nt; ++t) max_gl_seen = std::max(max_gl_seen, t_mgl[t]);
    }

    // 동일 스텝 τ_u(t)로 화학퍼텐셜 μ(X)·감도장 χ(X)·조석 수반 FFT ψ_T(X)를 지연 없이 생성
    double ts = 0.0; size_t tc = 0;
    uint32_t stride = std::max(1u, N / 60000u);
    for (uint32_t u = 0; u < N; u += stride) { ts += tau_u[u]; tc++; }
    float tau_ref = std::max(1.0f, float(ts / std::max<size_t>(1, tc)));
    double tsum = 0.0; int tcnt = 0;
    for (int iz = 4; iz < 28; iz += 4) for (int iy = 4; iy < 28; iy += 4) for (int ix = 4; ix < 28; ix += 4) {
      float dx0 = 0, dy0 = 0, dz0 = 0, tv = 0;
      far_fft.sample_tidal_apply((ix + 0.5f) * fcell + ox, (iy + 0.5f) * fcell + oy,
                                 (iz + 0.5f) * fcell + oz, ox, oy, oz, 1.0f / fcell,
                                 dx0, dy0, dz0, 0.0f, 1.0f, &tv);
      tsum += tv; tcnt++;
    }
    float tmean = std::max(1e-4f, float(tsum / std::max(1, tcnt)));
    const float eff_lambda = (!fixed_p1 && step == 0) ? 0.0f : lambda_var;
    // 단위 스케일 t_eps2 = tmean² + 단일 행렬 TSC 도함수 전치 조석 수반 FFT
    dpress.build_variational(all_ids, x, y, z, lv.mass, tau_u, tau_ref, far_fft, ox, oy, oz,
                             1.0f / fcell, tmean * tmean, gamma_var, eff_lambda,
                             gamma_var > 0.0f ? &agx_far : nullptr,
                             gamma_var > 0.0f ? &agy_far : nullptr,
                             gamma_var > 0.0f ? &agz_far : nullptr);
    if (gamma_var > 0.0f) far_fft.compute_tidal_adjoint_exact(agx_far, agy_far, agz_far, psi_tidal);

    if (!lv.events.empty()) {
      constexpr int n_dirs = 12;
      std::vector<std::array<float, 3>> dirs(n_dirs);
      double rot = step * 0.61803398875 * PI;
      float ca = float(std::cos(rot)), sa = float(std::sin(rot));
      for (int m = 0; m < n_dirs; ++m) {
        const auto& b = fib_dirs[(m * 2 + step) % 24];
        dirs[m] = {b[0] * ca - b[2] * sa, b[1], b[0] * sa + b[2] * ca};
      }
      const float w_dir = (k_hull * 1.15f) / float(n_dirs);
      const size_t ev_n = lv.events.size(), chunk = (ev_n + nt - 1) / nt;
      std::vector<std::thread> pool;
      for (int t = 0; t < nt; ++t) {
        size_t s = t * chunk, e = std::min(ev_n, s + chunk);
        if (s >= e) { tpush[t].clear(); continue; }
        pool.emplace_back([&, t, s, e]() {
          auto& lp = tpush[t]; lp.clear(); lp.reserve((e - s) * size_t(n_dirs));
          for (size_t ei = s; ei < e; ++ei) {
            const auto& ev = lv.events[ei];
            const float ev_mul = lv.ev_w[ei];
            for (int m = 0; m < n_dirs; ++m) {
              float dx = dirs[m][0], dy = dirs[m][1], dz = dirs[m][2];
              float p_min = 1e30f, p_max = -1e30f; int i_min = -1, i_max = -1;
              for (uint32_t u : ev) {
                float pr = x[u] * dx + y[u] * dy + z[u] * dz;
                if (pr < p_min) { p_min = pr; i_min = int(u); }
                if (pr > p_max) { p_max = pr; i_max = int(u); }
              }
              if (i_min >= 0 && i_max >= 0 && i_min != i_max) {
                float ew = w_dir * ev_mul * er_pair_norm * std::sqrt(lv.cond[i_min] * lv.cond[i_max]);
                if (hb > 0.0f) ew *= ((1.0f - hb) + hb * (std::max(0.0f, p_max - p_min) / 160.0f));
                lp.push_back({uint32_t(i_min), uint32_t(i_max), dx * ew, dy * ew, dz * ew});
              }
            }
          }
        });
      }
      for (auto& th : pool) th.join();
      for (int t = 0; t < nt; ++t) for (const auto& hp : tpush[t]) {
        hfx[hp.imin] += hp.fx; hfy[hp.imin] += hp.fy; hfz[hp.imin] += hp.fz;
        hfx[hp.imax] -= hp.fx; hfy[hp.imax] -= hp.fy; hfz[hp.imax] -= hp.fz;
      }
    }

    float inv_fc = 1.0f / fcell, eff_k_far = k_far * (ref_cell / std::max(8.0f, fcell));
    // 단위 스케일 tanh(τ/τ_ref)의 도함수 계수 1/τ_ref 및 정확한 조석 변분 스케일 2·k_press/(inv_c·fcell)
    const float inv_2tref = 1.0f / std::max(1.0f, tau_ref);
    const float var_cell_scale =
        (eff_lambda > 0.0f) ? (2.0f / std::max(1e-6f, dpress.inv_c)) * k_press : 0.0f;
    const float alpha_g = (eff_lambda > 0.0f) ? (eff_lambda / std::max(1.0f, tau_ref)) : 0.0f;
    const float tvar_scale =
        (gamma_var > 0.0f) ? ((2.0f * k_press) / (dpress.inv_c * fcell)) : 0.0f;

    // 동일 스텝 χ(x_u)·τ_u(t)로 질량 가중 q_cur[u] = m_u·k_var(u)·(...)를 먼저 확정한다.
    if (var_cell_scale > 0.0f) {
      std::vector<float> t_mkv(nt, 0.0f);
      const uint32_t chunk = (N + uint32_t(nt) - 1u) / uint32_t(nt);
      std::vector<std::thread> pool;
      for (int t = 0; t < nt; ++t) {
        uint32_t s = uint32_t(t) * chunk, e = std::min(N, s + chunk);
        if (s >= e) continue;
        pool.emplace_back([&, t, s, e]() {
          float lmkv = 0.0f;
          for (uint32_t u = s; u < e; ++u) {
            float chi_u = dpress.query_chi_trilinear(x[u], y[u], z[u]);
            float th = std::tanh(tau_u[u] * inv_2tref);
            float s_prime = inv_2tref * (1.0f - th * th);
            float k_var = var_cell_scale * chi_u * s_prime;
            if (k_var > lmkv) lmkv = k_var;
            k_var_arr[u] = k_var;
            // ∂(ρ·τ̄)/∂τ_v = m_v · s'(τ_v) · W 이므로 질량 m_u를 곱해 기록
            float km = k_var * lv.mass[u];
            q_cur[u].qx *= km; q_cur[u].qy *= km; q_cur[u].qz *= km; q_cur[u].c *= km;
          }
          t_mkv[t] = lmkv;
        });
      }
      for (auto& th : pool) th.join();
      for (int t = 0; t < nt; ++t) max_kvar_seen = std::max(max_kvar_seen, t_mkv[t]);

      // 야코비 공식 ∇ ln det(G_u) = α_g · tr(G_u^{-1} ∇T_u) 융합용 역행렬 G_u^{-1} 사전 계산
      if (alpha_g > 0.0f) {
        pfor_m(N, nt, [&](size_t ui) {
          uint32_t u = uint32_t(ui);
          const Sym3& Tu = T_arr[u];
          float a = 1.0f + alpha_g * Tu.xx, b = 1.0f + alpha_g * Tu.yy, c = 1.0f + alpha_g * Tu.zz;
          float d = alpha_g * Tu.xy, e = alpha_g * Tu.xz, f = alpha_g * Tu.yz;
          float c00 = b * c - f * f, c01 = e * f - d * c, c02 = d * f - e * b;
          float c11 = a * c - e * e, c12 = d * e - a * f, c22 = a * b - d * d;
          float det = a * c00 + d * c01 + e * c02;
          if (det > 1e-6f) {
            float id = 1.0f / det;
            Gi_arr[u] = {c00 * id, c11 * id, c22 * id, c01 * id, c02 * id, c12 * id};
          } else {
            Gi_arr[u] = {1, 1, 1, 0, 0, 0};
          }
        });
      }
      // 2패스: 현재 스텝 q_cur[v] 대칭 δτ_v/δx_u + 야코비 ∇ ln φ(φ = det^{-1/3}) 동시 융합
      pfor_m(N, nt, [&](size_t ui) {
        uint32_t u = uint32_t(ui);
        float ux = x[u], uy = y[u], uz = z[u], cu = lv.cond[u];
        float sfx = 0, sfy = 0, sfz = 0;
        const Sym3& Gu_inv = Gi_arr[u];
        float lg0 = 0, lg1 = 0, lg2 = 0, wsum2 = 0;
        if (lv.use_gap) {
          uint64_t gs = lv.goff[u], ge = lv.goff[u + 1];
          if (gs == ge) { sym_fx[u] = sym_fy[u] = sym_fz[u] = 0; glpx[u] = glpy[u] = glpz[u] = 0; return; }
          const uint8_t* p = gbase + gs; const uint8_t* end = gbase + ge;
          uint32_t v = uint32_t(int64_t(u) + unzigzag(get_uv(p)));
          while (true) {
            float dx = x[v] - ux, dy = y[v] - uy, dz = z[v] - uz;
            float id = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz + 1.0f);
            float iw = er_pair_norm * std::sqrt(cu * lv.cond[v]);
            float dhx = dx * id, dhy = dy * id, dhz = dz * id, wi = iw * id;
            const Vec4& qv = q_cur[v];
            float dotq = qv.qx * dhx + qv.qy * dhy + qv.qz * dhz;
            sfx -= wi * (qv.qx - dotq * dhx) + iw * qv.c * dhx;
            sfy -= wi * (qv.qy - dotq * dhy) + iw * qv.c * dhy;
            sfz -= wi * (qv.qz - dotq * dhz) + iw * qv.c * dhz;
            float gd0 = Gu_inv.xx * dhx + Gu_inv.xy * dhy + Gu_inv.xz * dhz;
            float gd1 = Gu_inv.xy * dhx + Gu_inv.yy * dhy + Gu_inv.yz * dhz;
            float gd2 = Gu_inv.xz * dhx + Gu_inv.yz * dhy + Gu_inv.zz * dhz;
            float dgd = dhx * gd0 + dhy * gd1 + dhz * gd2;
            lg0 += iw * (dgd * dhx - 2.0f * gd0);
            lg1 += iw * (dgd * dhy - 2.0f * gd1);
            lg2 += iw * (dgd * dhz - 2.0f * gd2);
            wsum2 += iw;
            if (p >= end) break;
            v += get_uv(p) + 1u;
          }
        } else {
          for (uint64_t p = lv.off[u]; p < lv.off[u + 1]; ++p) {
            uint32_t v = lv.adj[p];
            float dx = x[v] - ux, dy = y[v] - uy, dz = z[v] - uz;
            float id = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz + 1.0f);
            float iw = lv.is_unit_w ? (er_pair_norm * std::sqrt(cu * lv.cond[v])) : lv.ew[p];
            float dhx = dx * id, dhy = dy * id, dhz = dz * id, wi = iw * id;
            const Vec4& qv = q_cur[v];
            float dotq = qv.qx * dhx + qv.qy * dhy + qv.qz * dhz;
            sfx -= wi * (qv.qx - dotq * dhx) + iw * qv.c * dhx;
            sfy -= wi * (qv.qy - dotq * dhy) + iw * qv.c * dhy;
            sfz -= wi * (qv.qz - dotq * dhz) + iw * qv.c * dhz;
            float gd0 = Gu_inv.xx * dhx + Gu_inv.xy * dhy + Gu_inv.xz * dhz;
            float gd1 = Gu_inv.xy * dhx + Gu_inv.yy * dhy + Gu_inv.yz * dhz;
            float gd2 = Gu_inv.xz * dhx + Gu_inv.yz * dhy + Gu_inv.zz * dhz;
            float dgd = dhx * gd0 + dhy * gd1 + dhz * gd2;
            lg0 += iw * (dgd * dhx - 2.0f * gd0);
            lg1 += iw * (dgd * dhy - 2.0f * gd1);
            lg2 += iw * (dgd * dhz - 2.0f * gd2);
            wsum2 += iw;
          }
        }
        sym_fx[u] = sfx; sym_fy[u] = sfy; sym_fz[u] = sfz;
        if (wsum2 > 1e-6f) {
          float sgl = -alpha_g / (3.0f * wsum2);
          glpx[u] = lg0 * sgl; glpy[u] = lg1 * sgl; glpz[u] = lg2 * sgl;
        } else {
          glpx[u] = glpy[u] = glpz[u] = 0.0f;
        }
      });
    } else {
      std::fill(k_var_arr.begin(), k_var_arr.end(), 0.0f);
      std::fill(sym_fx.begin(), sym_fx.end(), 0.0f);
      std::fill(sym_fy.begin(), sym_fy.end(), 0.0f);
      std::fill(sym_fz.begin(), sym_fz.end(), 0.0f);
      std::fill(glpx.begin(), glpx.end(), 0.0f);
      std::fill(glpy.begin(), glpy.end(), 0.0f);
      std::fill(glpz.begin(), glpz.end(), 0.0f);
    }

    // 전 힘 합산 뒤 동일한 부피 보존(Unimodular) 공변 계량 G~_u^{-1} = adj(G_u)/det^{2/3} 일괄 적용 (det ≡ 1)
    std::vector<double> t_a2(nt, 0.0), t_x2(nt, 0.0), t_cr(nt, 0.0), t_ar(nt, 0.0); std::vector<float> t_mcr(nt, 0.0f);
    {
      const uint32_t chunk = (N + uint32_t(nt) - 1u) / uint32_t(nt);
      std::vector<std::thread> pool;
      for (int t = 0; t < nt; ++t) {
        uint32_t s = uint32_t(t) * chunk, e = std::min(N, s + chunk);
        if (s >= e) continue;
        pool.emplace_back([&, t, s, e]() {
          double la2 = 0.0, lx2 = 0.0, lcr = 0.0, lar = 0.0; float lmcr = 0.0f;
          for (uint32_t u = s; u < e; ++u) {
            float rfx = 0, rfy = 0, rfz = 0, pfx = 0, pfy = 0, pfz = 0;
            far_fft.sample(x[u], y[u], z[u], ox, oy, oz, inv_fc, rfx, rfy, rfz);
            dpress.query_force_trilinear(x[u], y[u], z[u], pfx, pfy, pfz);
            float inv_m = 1.0f / std::max(1.0f, lv.mass[u]);
            float vfx = 0.0f, vfy = 0.0f, vfz = 0.0f;
            if (var_cell_scale > 0.0f) {
              float k_var = k_var_arr[u];
              vfx = k_var * gtaux[u] + sym_fx[u] * inv_m;
              vfy = k_var * gtauy[u] + sym_fy[u] * inv_m;
              vfz = k_var * gtauz[u] + sym_fz[u] * inv_m;
            }
            float tfx = 0.0f, tfy = 0.0f, tfz = 0.0f;
            if (tvar_scale > 0.0f) {
              // 정확한 양의 부호 1× TSC 기울기 +∇ψ_T 로 -∂E_var/∂x_u / m_u 적용
              far_fft.sample_grad_pos(psi_tidal, x[u], y[u], z[u], ox, oy, oz, inv_fc, tfx, tfy, tfz);
              tfx *= tvar_scale; tfy *= tvar_scale; tfz *= tvar_scale;
            }
            float ax = rfx * eff_k_far + pfx * k_press + vfx + tfx + hfx[u] * inv_m;
            float ay = rfy * eff_k_far + pfy * k_press + vfy + tfy + hfy[u] * inv_m;
            float az = rfz * eff_k_far + pfz * k_press + vfz + tfz + hfz[u] * inv_m;
            if (alpha_g > 0.0f) {
              const Sym3& Tu = T_arr[u];
              float a = 1.0f + alpha_g * Tu.xx, b = 1.0f + alpha_g * Tu.yy, c = 1.0f + alpha_g * Tu.zz;
              float d = alpha_g * Tu.xy, e = alpha_g * Tu.xz, f = alpha_g * Tu.yz;
              float c00 = b * c - f * f, c01 = e * f - d * c, c02 = d * f - e * b;
              float c11 = a * c - e * e, c12 = d * e - a * f, c22 = a * b - d * d;
              float det = a * c00 + d * c01 + e * c02;
              if (det > 1e-6f) {
                float d13 = std::cbrt(det), idet = 1.0f / (d13 * d13);
                float nx = (c00 * ax + c01 * ay + c02 * az) * idet;
                float ny = (c01 * ax + c11 * ay + c12 * az) * idet;
                float nz = (c02 * ax + c12 * ay + c22 * az) * idet;
                ax = nx; ay = ny; az = nz;
                // 완전 부피 보존 측지선 크리스토펠 벡터 Γ̃^k_{ij} v^i v^j 계산 후 cv에 저장
                float id_raw = 1.0f / det;
                float hc = 0.5f * alpha_g;
                float c0 = hc * cvx[u], c1 = hc * cvy[u], c2 = hc * cvz[u];
                float ck0 = (c00 * c0 + c01 * c1 + c02 * c2) * id_raw;
                float ck1 = (c01 * c0 + c11 * c1 + c12 * c2) * id_raw;
                float ck2 = (c02 * c0 + c12 * c1 + c22 * c2) * id_raw;
                float vux = vx[u], vuy = vy[u], vuz = vz[u];
                float g0 = glpx[u], g1 = glpy[u], g2 = glpz[u];
                float v_glp = vux * g0 + vuy * g1 + vuz * g2;
                float Gv0 = a * vux + d * vuy + e * vuz;
                float Gv1 = d * vux + b * vuy + f * vuz;
                float Gv2 = e * vux + f * vuy + c * vuz;
                float vGv = vux * Gv0 + vuy * Gv1 + vuz * Gv2;
                float ig0 = (c00 * g0 + c01 * g1 + c02 * g2) * id_raw;
                float ig1 = (c01 * g0 + c11 * g1 + c12 * g2) * id_raw;
                float ig2 = (c02 * g0 + c12 * g1 + c22 * g2) * id_raw;
                ck0 += v_glp * vux - 0.5f * vGv * ig0;
                ck1 += v_glp * vuy - 0.5f * vGv * ig1;
                ck2 += v_glp * vuz - 0.5f * vGv * ig2;
                cvx[u] = ck0; cvy[u] = ck1; cvz[u] = ck2;
                float cn = std::sqrt(ck0 * ck0 + ck1 * ck1 + ck2 * ck2);
                float an = std::sqrt(ax * ax + ay * ay + az * az);
                lcr += cn; lar += an; if (cn > lmcr) lmcr = cn;
              }
            }
            accx[u] = ax; accy[u] = ay; accz[u] = az;
            la2 += double(ax) * ax + double(ay) * ay + double(az) * az;
            lx2 += double(x[u]) * x[u] + double(y[u]) * y[u] + double(z[u]) * z[u];
          }
          t_a2[t] = la2; t_x2[t] = lx2; t_cr[t] = lcr; t_ar[t] = lar; t_mcr[t] = lmcr;
        });
      }
      for (auto& th : pool) th.join();
    }

    // 전역 유효 진동수 ω_eff = √(Σ|a|²/Σ|x|²) 기반 임계 감쇠 및 자동 스텝(dt = 0.5·v_damp, 고정 0.34f·spd<=45 캡 제거)
    double A2 = 0.0, X2 = 0.0;
    for (int t = 0; t < nt; ++t) { A2 += t_a2[t]; X2 += t_x2[t]; sum_cr += t_cr[t]; sum_ar += t_ar[t]; max_cr = std::max(max_cr, t_mcr[t]); }
    double w_ax = (X2 > 1e-12) ? std::sqrt(A2 / X2) : 0.0;
    float v_damp = float(std::exp(-std::sqrt(w_ax)));
    float dt_eff = 0.5f * v_damp;
    min_vd = std::min(min_vd, v_damp); max_vd = std::max(max_vd, v_damp);
    min_dt = std::min(min_dt, dt_eff); max_dt = std::max(max_dt, dt_eff);
    std::vector<float> t_mspd(nt, 0.0f);
    std::vector<double> t_fpres(nt, 0.0), t_fpcnt(nt, 0.0);
    {
      const uint32_t chunk = (N + uint32_t(nt) - 1u) / uint32_t(nt);
      std::vector<std::thread> pool;
      for (int t = 0; t < nt; ++t) {
        uint32_t s = uint32_t(t) * chunk, e = std::min(N, s + chunk);
        if (s >= e) continue;
        pool.emplace_back([&, t, s, e]() {
          float lmsp = 0.0f;
          double lres = 0.0, lcnt = 0.0;
          for (uint32_t u = s; u < e; ++u) {
            // 2차 반암시적 중점 Verlet 속도 갱신:
            // v = (v_0 + G̃⁻¹(F/m)·dt - Γ̃(v_mid, v_mid))·v_damp, v_mid = (v_0 + v)/2 (고정점 2회 수렴)
            float v0x = vx[u], v0y = vy[u], v0z = vz[u];
            float rhsx = v0x + accx[u] * dt_eff;
            float rhsy = v0y + accy[u] * dt_eff;
            float rhsz = v0z + accz[u] * dt_eff;
            float vnx = (rhsx - (alpha_g > 0.0f ? cvx[u] : 0.0f)) * v_damp;
            float vny = (rhsy - (alpha_g > 0.0f ? cvy[u] : 0.0f)) * v_damp;
            float vnz = (rhsz - (alpha_g > 0.0f ? cvz[u] : 0.0f)) * v_damp;
            if (alpha_g > 0.0f) {
              const Sym3& Tu = T_arr[u];
              float a = 1.0f + alpha_g * Tu.xx, b = 1.0f + alpha_g * Tu.yy, c = 1.0f + alpha_g * Tu.zz;
              float d = alpha_g * Tu.xy, e = alpha_g * Tu.xz, f = alpha_g * Tu.yz;
              float c00 = b * c - f * f, c01 = e * f - d * c, c02 = d * f - e * b;
              float c11 = a * c - e * e, c12 = d * e - a * f, c22 = a * b - d * d;
              float det = a * c00 + d * c01 + e * c02;
              if (det > 1e-6f) {
                float id_raw = 1.0f / det, hc = 0.5f * alpha_g;
                const Sym3R3& aa = A10_arr[u];
                float rx = rbx[u], ry = rby[u], rz = rbz[u];
                float g0 = glpx[u], g1 = glpy[u], g2 = glpz[u];
                float ig0 = (c00 * g0 + c01 * g1 + c02 * g2) * id_raw;
                float ig1 = (c01 * g0 + c11 * g1 + c12 * g2) * id_raw;
                float ig2 = (c02 * g0 + c12 * g1 + c22 * g2) * id_raw;
                for (int fp = 0; fp < 2; ++fp) {
                  float mx = 0.5f * (v0x + vnx), my = 0.5f * (v0y + vny), mz = 0.5f * (v0z + vnz);
                  float mx2 = mx * mx, my2 = my * my, mz2 = mz * mz;
                  float mxy = 2.0f * mx * my, mxz = 2.0f * mx * mz, myz = 2.0f * my * mz;
                  float two_v2 = 2.0f * (mx2 + my2 + mz2);
                  float c0 = hc * (aa.xxx * mx2 + aa.xxy * mxy + aa.xxz * mxz +
                                   aa.xyy * my2 + aa.xyz * myz + aa.xzz * mz2 - two_v2 * rx);
                  float c1 = hc * (aa.xxy * mx2 + aa.xyy * mxy + aa.xyz * mxz +
                                   aa.yyy * my2 + aa.yyz * myz + aa.yzz * mz2 - two_v2 * ry);
                  float c2 = hc * (aa.xxz * mx2 + aa.xyz * mxy + aa.xzz * mxz +
                                   aa.yyz * my2 + aa.yzz * myz + aa.zzz * mz2 - two_v2 * rz);
                  float ck0 = (c00 * c0 + c01 * c1 + c02 * c2) * id_raw;
                  float ck1 = (c01 * c0 + c11 * c1 + c12 * c2) * id_raw;
                  float ck2 = (c02 * c0 + c12 * c1 + c22 * c2) * id_raw;
                  float v_glp = mx * g0 + my * g1 + mz * g2;
                  float Gv0 = a * mx + d * my + e * mz;
                  float Gv1 = d * mx + b * my + f * mz;
                  float Gv2 = e * mx + f * my + c * mz;
                  float vGv = mx * Gv0 + my * Gv1 + mz * Gv2;
                  ck0 += v_glp * mx - 0.5f * vGv * ig0;
                  ck1 += v_glp * my - 0.5f * vGv * ig1;
                  ck2 += v_glp * mz - 0.5f * vGv * ig2;
                  float px = (rhsx - ck0) * v_damp;
                  float py = (rhsy - ck1) * v_damp;
                  float pz = (rhsz - ck2) * v_damp;
                  if (fp == 1) {
                    float ddx = px - vnx, ddy = py - vny, ddz = pz - vnz;
                    lres += std::sqrt(ddx * ddx + ddy * ddy + ddz * ddz);
                    lcnt += 1.0;
                  }
                  vnx = px; vny = py; vnz = pz;
                }
              }
            }
            vx[u] = vnx; vy[u] = vny; vz[u] = vnz;
            float spd = std::sqrt(vnx * vnx + vny * vny + vnz * vnz);
            if (spd > lmsp) lmsp = spd;
            x[u] += vnx; y[u] += vny; z[u] += vnz;
          }
          t_mspd[t] = lmsp;
          t_fpres[t] = lres;
          t_fpcnt[t] = lcnt;
        });
      }
      for (auto& th : pool) th.join();
      for (int t = 0; t < nt; ++t) {
        max_spd_seen = std::max(max_spd_seen, t_mspd[t]);
        sum_fpres += t_fpres[t];
        fp_cnt += t_fpcnt[t];
      }
    }
  }
  std::cout << "  [geodesic " << (lv.use_gap ? "L0" : "L1") << "] max_c=" << std::setprecision(3) << max_cr
            << " mean_|c|/mean_|a|=" << std::setprecision(4) << (sum_ar > 0 ? sum_cr / sum_ar : 0.0)
            << " fp_res=" << std::setprecision(6) << (fp_cnt > 0 ? sum_fpres / fp_cnt : 0.0) << "\n";
  std::cout << "  [sync-tau " << (lv.use_gap ? "L0" : "L1") << "] noclamp autodt max_kvar="
            << std::setprecision(3) << max_kvar_seen << " max_gl=" << max_gl_seen
            << " max_spd=" << max_spd_seen << " vd=[" << min_vd << "," << max_vd
            << "] dt=[" << min_dt << "," << max_dt << "]\n";
}

static void run_mera2(const std::vector<uint32_t>& bb_list, const std::vector<uint64_t>& off_all,
                      const std::vector<uint32_t>& adj_all,
                      const std::vector<std::vector<uint32_t>>& events_all,
                      const std::vector<float>& mass_all, const std::vector<float>& cond_all,
                      float er_pair_norm, uint32_t rng_seed, float k_hull, float gamma_var,
                      float lambda_var, float k_cap, int l0_iters, int nt,
                      FarFft3D& far_fft, DensityPressure64& dpress,
                      const std::vector<std::array<float, 3>>& fib_dirs,
                      std::vector<float>& x_out, std::vector<float>& y_out,
                      std::vector<float>& z_out, std::vector<float>& tau_out) {
  auto t_start = std::chrono::steady_clock::now();
  const uint32_t N_all = uint32_t(mass_all.size());
  const uint32_t N0 = uint32_t(bb_list.size());
  std::vector<uint32_t> g2l(N_all, UINT32_MAX);
  for (uint32_t i = 0; i < N0; ++i) g2l[bb_list[i]] = i;

  Level L0;
  L0.N = N0; L0.is_unit_w = true;
  L0.off.resize(N0 + 1, 0); L0.mass.resize(N0); L0.cond.resize(N0);
  double m_tot = 0.0;
  uint64_t cur = 0;
  for (uint32_t i = 0; i < N0; ++i) {
    uint32_t g = bb_list[i];
    L0.mass[i] = mass_all[g]; m_tot += mass_all[g]; L0.cond[i] = cond_all[g];
    L0.off[i] = cur; cur += (off_all[g + 1] - off_all[g]);
  }
  L0.off[N0] = cur;
  L0.adj.resize(cur);
  pfor_m(N0, nt, [&](size_t i) {
    uint32_t g = bb_list[i]; uint64_t dst = L0.off[i];
    for (uint64_t p = off_all[g]; p < off_all[g + 1]; ++p) L0.adj[dst++] = g2l[adj_all[p]];
  });
  L0.events.reserve(events_all.size()); L0.ev_w.reserve(events_all.size());
  for (const auto& ev : events_all) {
    std::vector<uint32_t> lev; lev.reserve(ev.size());
    for (uint32_t g : ev) if (g2l[g] != UINT32_MAX) lev.push_back(g2l[g]);
    if (lev.size() >= 2) { L0.events.push_back(std::move(lev)); L0.ev_w.push_back(1.0f); }
  }

  Level L1 = coarsen_l1(L0, er_pair_norm, 2, nt, rng_seed, k_cap);
  double tc = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  std::cout << "  [mera2] L0=" << N0 << " (E=" << L0.adj.size() << ") -> L1=" << L1.N
            << " (E=" << L1.adj.size() << ", avg_d=" << std::fixed << std::setprecision(1)
            << double(L1.adj.size()) / std::max(1u, L1.N) << ", ev=" << L1.events.size()
            << ") coarsen=" << std::setprecision(2) << tc << "s\n";

  // 단 1회의 빅뱅: 3D R₃ 저불일치 준난수 구면 (x^4 = x + 1의 해 φ₃ ≈ 1.220744)
  // RNG 밀도 뭉침·멀티시드 선별·void_bell 상수 없이 수학적으로 가장 균일한 등방 초기 우주를 만든다.
  const double phi3 = 1.22074408460575947536;
  const double a1 = 1.0 / phi3, a2 = 1.0 / (phi3 * phi3), a3 = 1.0 / (phi3 * phi3 * phi3);
  std::vector<float> bx1(L1.N), by1(L1.N), bz1(L1.N);
  std::vector<float> bvx1(L1.N, 0), bvy1(L1.N, 0), bvz1(L1.N, 0), bt1(L1.N, 0);
  for (uint32_t i = 0; i < L1.N; ++i) {
    double u1 = std::fmod(0.5 + a1 * (i + 1), 1.0);
    double u2 = std::fmod(0.5 + a2 * (i + 1), 1.0);
    double u3 = std::fmod(0.5 + a3 * (i + 1), 1.0);
    float th = float(u1 * 2.0 * PI);
    float ph = std::acos(float(2.0 * u2 - 1.0));
    float r = std::cbrt(float(u3)) * 320.0f;
    bx1[i] = r * std::sin(ph) * std::cos(th);
    by1[i] = r * std::sin(ph) * std::sin(th);
    bz1[i] = r * std::cos(ph);
  }
  // L1 ≡ L0 동일 물리 법칙(fixed_p1=true): 상전이(p2_end=36/p_trans=12) 및 d/160 스케일 제거
  run_level(L1, er_pair_norm, 80, 0, 0, true, k_hull, gamma_var, lambda_var, m_tot, nt,
            far_fft, dpress, fib_dirs, bx1, by1, bz1, bvx1, bvy1, bvz1, bt1);
  std::cout << "  [mera2] L1 init=R3 quasirandom sphere (1 Big Bang, 0 cherry-pick) -> 80 steps\n";

  // Prolongate L1 -> L0: mt19937 RNG 없이 단일 빅뱅과 동일한 R₃ 저불일치 준난수 구면(r<=2) 미세 분리
  std::vector<float> x0(N0), y0(N0), z0(N0), vx0(N0, 0), vy0(N0, 0), vz0(N0, 0), t0(N0, 0);
  std::vector<uint32_t> l2g = bb_list;
  for (uint32_t i = 0; i < N0; ++i) {
    uint32_t p = L0.parent[i];
    double u1 = std::fmod(0.5 + a1 * (i + 1), 1.0);
    double u2 = std::fmod(0.5 + a2 * (i + 1), 1.0);
    double u3 = std::fmod(0.5 + a3 * (i + 1), 1.0);
    float th = float(u1 * 2.0 * PI), ph = std::acos(float(2.0 * u2 - 1.0));
    float rr = std::cbrt(float(u3)) * 2.0f;
    x0[i] = bx1[p] + rr * std::sin(ph) * std::cos(th);
    y0[i] = by1[p] + rr * std::sin(ph) * std::sin(th);
    z0[i] = bz1[p] + rr * std::cos(ph);
    vx0[i] = bvx1[p] * 0.5f; vy0[i] = bvy1[p] * 0.5f; vz0[i] = bvz1[p] * 0.5f;
    t0[i] = bt1[p];
  }

  // Morton3D Z-order 재정렬 + LEB128 gap-varint 압축 영역 직접 연산!
  auto tm = std::chrono::steady_clock::now();
  float mnx = 1e30f, mxx = -1e30f, mny = 1e30f, mxy = -1e30f, mnz = 1e30f, mxz = -1e30f;
  for (uint32_t u = 0; u < N0; ++u) {
    mnx = std::min(mnx, x0[u]); mxx = std::max(mxx, x0[u]);
    mny = std::min(mny, y0[u]); mxy = std::max(mxy, y0[u]);
    mnz = std::min(mnz, z0[u]); mxz = std::max(mxz, z0[u]);
  }
  float ix_s = 1023.0f / std::max(1e-3f, mxx - mnx);
  float iy_s = 1023.0f / std::max(1e-3f, mxy - mny);
  float iz_s = 1023.0f / std::max(1e-3f, mxz - mnz);
  std::vector<std::pair<uint32_t, uint32_t>> keys(N0);
  for (uint32_t u = 0; u < N0; ++u) {
    uint32_t xi = uint32_t(std::clamp(int((x0[u] - mnx) * ix_s), 0, 1023));
    uint32_t yi = uint32_t(std::clamp(int((y0[u] - mny) * iy_s), 0, 1023));
    uint32_t zi = uint32_t(std::clamp(int((z0[u] - mnz) * iz_s), 0, 1023));
    keys[u] = {part1by2(xi) | (part1by2(yi) << 1) | (part1by2(zi) << 2), u};
  }
  std::sort(keys.begin(), keys.end());
  std::vector<uint32_t> o2n(N0), n2o(N0);
  for (uint32_t r = 0; r < N0; ++r) { o2n[keys[r].second] = r; n2o[r] = keys[r].second; }
  auto perm_f = [&](std::vector<float>& a) {
    std::vector<float> b(N0);
    for (uint32_t u = 0; u < N0; ++u) b[o2n[u]] = a[u];
    a.swap(b);
  };
  perm_f(x0); perm_f(y0); perm_f(z0); perm_f(vx0); perm_f(vy0); perm_f(vz0); perm_f(t0);
  perm_f(L0.mass); perm_f(L0.cond);
  {
    std::vector<uint32_t> nl(N0);
    for (uint32_t u = 0; u < N0; ++u) nl[o2n[u]] = l2g[u];
    l2g.swap(nl);
  }
  for (auto& ev : L0.events) for (uint32_t& u : ev) u = o2n[u];

  std::vector<std::vector<uint8_t>> grows(N0);
  pfor_m(N0, nt, [&](size_t nu) {
    uint32_t ou = n2o[nu]; uint64_t s = L0.off[ou], e = L0.off[ou + 1];
    if (s == e) return;
    std::vector<uint32_t> nbrs; nbrs.reserve(size_t(e - s));
    for (uint64_t p = s; p < e; ++p) nbrs.push_back(o2n[L0.adj[p]]);
    std::sort(nbrs.begin(), nbrs.end());
    auto& out = grows[nu]; out.reserve(nbrs.size() * 2);
    put_uv(out, zigzag(int64_t(nbrs[0]) - int64_t(nu)));
    for (size_t k = 1; k < nbrs.size(); ++k) put_uv(out, nbrs[k] - nbrs[k - 1] - 1u);
  });
  L0.goff.assign(N0 + 1, 0);
  uint64_t gtot = 0;
  for (uint32_t u = 0; u < N0; ++u) { L0.goff[u] = gtot; gtot += grows[u].size(); }
  L0.goff[N0] = gtot;
  L0.gdata.resize(gtot);
  pfor_m(N0, nt, [&](size_t u) {
    if (!grows[u].empty()) std::memcpy(&L0.gdata[L0.goff[u]], grows[u].data(), grows[u].size());
  });
  L0.use_gap = true;
  L0.off.clear(); L0.off.shrink_to_fit();
  L0.adj.clear(); L0.adj.shrink_to_fit();
  double gap_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tm).count();
  std::cout << "  [mera2] L0 Morton3D+gap-uv=" << std::setprecision(2) << gap_s << "s ("
            << std::setprecision(1) << (L0.gdata.size() / 1e6) << " MB) -> " << l0_iters << " steps\n";

  run_level(L0, er_pair_norm, l0_iters, 0, 0, true, k_hull, gamma_var, lambda_var, m_tot, nt,
            far_fft, dpress, fib_dirs, x0, y0, z0, vx0, vy0, vz0, t0);

  for (uint32_t i = 0; i < N0; ++i) {
    uint32_t g = l2g[i];
    x_out[g] = x0[i]; y_out[g] = y0[i]; z_out[g] = z0[i]; tau_out[g] = t0[i];
  }
}

}  // namespace mera2

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: sim_cosmic_3d <data_dir> [backbone_n=25000] [iters_bb=140]\n";
    return 1;
  }
  const std::string data = argv[1];
  const size_t bb_target = (argc >= 3) ? std::stoull(argv[2]) : 25000;
  const int iters_bb = (argc >= 4) ? std::stoi(argv[3]) : 140;
  const bool is_tentri = (argc >= 5 && std::string(argv[4]) == "unified_tentri");
  const bool is_mera2 = (argc >= 5 && std::string(argv[4]) == "mera2");
  const bool is_var = is_mera2 || (argc >= 5 && std::string(argv[4]) == "unified_var");
  const bool is_tau_shield = (argc >= 5 && std::string(argv[4]) == "unified_tau_shield");
  const bool is_adelic_I = is_var || is_tau_shield || (argc >= 5 && std::string(argv[4]) == "unified_adelic_I");
  const bool is_tidalk = (!is_var && is_adelic_I) || (argc >= 5 && std::string(argv[4]) == "unified_tidalk");
  const float stress_beta = (argc >= 9) ? float(std::atof(argv[8])) : 0.30f;
  const float mera_kcap = (is_mera2 && argc >= 10) ? float(std::atof(argv[9])) : 28.0f;
  const int mera_l0_it = (is_mera2 && argc >= 11) ? std::stoi(argv[10]) : 100;
  const bool is_unified = is_var || is_tentri || is_tidalk || (argc >= 5 && std::string(argv[4]) == "unified");
  const float abi_gamma = (argc >= 8) ? float(std::atof(argv[7])) : 0.35f;
  const bool is_phase80 = is_unified || (argc >= 5 && std::string(argv[4]) == "phase80");
  const bool is_phase = (argc >= 5 && (std::string(argv[4]) == "phase" || is_phase80));
  const bool is_korteweg0 = (argc >= 5 && (std::string(argv[4]) == "korteweg0" || is_phase));
  const bool is_korteweg = (argc >= 5 && (std::string(argv[4]) == "korteweg" || is_korteweg0));
  const bool is_eig_efften = (argc >= 5 && (std::string(argv[4]) == "eig_efften" || is_korteweg));
  const bool is_arakelov = (argc >= 5 && std::string(argv[4]) == "arakelov");
  const bool is_effric = (argc >= 5 && std::string(argv[4]) == "effric");
  const bool is_efften = (argc >= 5 && (std::string(argv[4]) == "efften" || is_arakelov || is_eig_efften));
  const bool is_effres = (argc >= 5 && (std::string(argv[4]) == "effres" || is_effric || is_efften));
  const bool is_ricci = (argc >= 5 && (std::string(argv[4]) == "ricci" || is_effric));
  const bool is_smooth_only = (argc >= 5 && (std::string(argv[4]) == "smooth" || is_effres || is_ricci));
  const bool is_tensor = (argc >= 5 && (std::string(argv[4]) == "tensor" || is_smooth_only));
  const bool use_smooth_gauss = is_tensor && !is_korteweg;
  const float tensor_gamma = (is_korteweg || (is_smooth_only && !is_efften)) ? 0.0f : 0.72f;
  const float kort_kappa = (is_korteweg && !is_korteweg0) ? 0.05f : 0.0f;
  // 백본 CSR 가중 엣지 테이블은 ricci·effric뿐 아니라 arakelov(공통 이웃 계보+Δyear 초거리)에서도 재사용한다.
  const bool use_bb_weighted = is_ricci || is_arakelov;
  const bool is_pure3 = (argc >= 5 && (std::string(argv[4]) == "pure3" || is_tensor));
  const bool is_pure = (argc >= 5 && (std::string(argv[4]) == "pure" || is_pure3));
  // eig_efften/korteweg은 고유벡터 시드를 쓰되, phase 모드는 균일 랜덤 출발 + p:2->1 상전이로 자체 수렴한다!
  const bool use_eigen_seed = (!is_pure || is_eig_efften) && !is_phase;
  const uint32_t rng_seed = (argc >= 6) ? uint32_t(std::stoul(argv[5])) : 42u;
  // pure/pure3/tensor 모드도 등가 원리(F = m·a, sqrt(deg) 보정 0)를 공유하되, 시드·구속·어닐링·냉각·슬리핑을 전부 끈다.
  // tensor는 pure3(k_press=13.5)의 스칼라 압력만 3x3 헤시안 이방성 텐서 압력으로 바꾼 대조 실험이다.
  const bool is_newton = (argc >= 5 && (std::string(argv[4]) == "newton" || is_pure));
  const bool use_press = !is_pure || is_pure3;
  const int n_threads = std::max(1, int(std::thread::hardware_concurrency()));
  auto t_all = std::chrono::steady_clock::now();

  // 1) nodes.bin / adj.bin / observers.bin / eff_res.bin / louvain.bin 로드
  std::ifstream nf(data + "/nodes.bin", std::ios::binary);
  RawNodeHeader nh{};
  if (!nf || !nf.read(reinterpret_cast<char*>(&nh), sizeof(nh)) || nh.magic != 0x43574E31u) {
    std::cerr << "Failed to read nodes.bin\n"; return 1;
  }
  const uint32_t N = nh.n_nodes;
  std::vector<RawNode> nodes(N);
  nf.read(reinterpret_cast<char*>(nodes.data()), size_t(N) * sizeof(RawNode));

  std::ifstream af(data + "/adj.bin", std::ios::binary);
  AdjHeader ah{};
  if (!af || !af.read(reinterpret_cast<char*>(&ah), sizeof(ah)) || ah.magic != 0x43574131u) {
    std::cerr << "Failed to read adj.bin\n"; return 1;
  }
  std::vector<uint64_t> off(N + 1);
  std::vector<uint32_t> adj(ah.n_undir * 2);
  af.read(reinterpret_cast<char*>(off.data()), (N + 1) * 8);
  af.read(reinterpret_cast<char*>(adj.data()), ah.n_undir * 2 * 4);
  std::vector<uint32_t> deg(N, 0);
  for (uint32_t i = 0; i < N; ++i) deg[i] = uint32_t(off[i + 1] - off[i]);

  std::vector<std::vector<uint32_t>> events;
  std::vector<std::vector<uint32_t>> extra_adj(N);
  std::vector<uint32_t> deg_hull = deg;
  {
    std::ifstream obf(data + "/observers.bin", std::ios::binary);
    ObsHeader obh{};
    if (obf && obf.read(reinterpret_cast<char*>(&obh), sizeof(obh)) && obh.magic == 0x43574F31u) {
      std::vector<uint32_t> obo(obh.n_events + 1), obr(obh.total_refs);
      obf.read(reinterpret_cast<char*>(obo.data()), obo.size() * 4);
      obf.read(reinterpret_cast<char*>(obr.data()), obr.size() * 4);
      for (uint32_t e = 0; e < obh.n_events; ++e) {
        uint32_t s = obo[e], t = obo[e + 1];
        if (t - s < 2 || t - s > 40) continue;
        std::vector<uint32_t> ev;
        for (uint32_t p = s; p < t; ++p) if (obr[p] < N) ev.push_back(obr[p]);
        if (ev.size() < 2) continue;
        for (uint32_t u : ev) deg_hull[u]++;
        for (size_t a = 0; a < ev.size(); ++a) {
          uint32_t ua = ev[a], ub = ev[(a + 1) % ev.size()];
          if (ua != ub) { extra_adj[ua].push_back(ub); extra_adj[ub].push_back(ua); }
        }
        events.push_back(std::move(ev));
      }
    }
  }

  std::vector<float> er(N, 0.0f);
  bool use_er = false;
  {
    std::ifstream ef(data + "/eff_res.bin", std::ios::binary);
    EffResHeader eh{};
    if (ef && ef.read(reinterpret_cast<char*>(&eh), sizeof(eh)) && eh.magic == 0x43575231u) {
      ef.read(reinterpret_cast<char*>(er.data()), N * 4);
      use_er = true;
    }
  }

  std::vector<int32_t> comm(N, -1);
  bool has_louvain = false;
  {
    std::ifstream lf(data + "/louvain.bin", std::ios::binary);
    LouvainHeader lh{};
    if (lf && lf.read(reinterpret_cast<char*>(&lh), sizeof(lh)) && lh.magic == 0x43574C31u &&
        lh.n_nodes == N) {
      lf.read(reinterpret_cast<char*>(comm.data()), size_t(N) * 4);
      has_louvain = true;
    }
  }

  // Stage 1 백본 선별 (유효저항 합 기준)
  std::vector<uint32_t> order(N); std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    double sa = use_er ? ((er[a] > 0 ? 1e6 : (deg_hull[a] > 0 ? 1e4 : 0.0)) + er[a])
                       : ((deg_hull[a] > 0 ? 1e6 : 0.0) + std::log1p(deg_hull[a]) * 30.0 + nodes[a].cited * 0.01);
    double sb = use_er ? ((er[b] > 0 ? 1e6 : (deg_hull[b] > 0 ? 1e4 : 0.0)) + er[b])
                       : ((deg_hull[b] > 0 ? 1e6 : 0.0) + std::log1p(deg_hull[b]) * 30.0 + nodes[b].cited * 0.01);
    return sa > sb;
  });
  uint32_t n_conn = 0;
  for (uint32_t i = 0; i < N; ++i) if (deg_hull[i] > 0) n_conn++;
  size_t n_bb = is_unified ? size_t(n_conn) : std::min<size_t>(n_conn, bb_target);
  std::vector<uint8_t> is_bb(N, 0);
  std::vector<uint32_t> bb_list;
  if (is_unified) {
    bb_list.reserve(n_conn);
    for (uint32_t i = 0; i < N; ++i) {
      if (deg_hull[i] > 0) { is_bb[i] = 1; bb_list.push_back(i); }
    }
  } else {
    bb_list.assign(order.begin(), order.begin() + n_bb);
    for (uint32_t u : bb_list) is_bb[u] = 1;
  }

  // 2) 초기 시드: 일반 모드는 결정론적 3D 고유벡터(v_2, v_3, v_4), pure 모드는 균일 랜덤 구(초기 우주)
  auto t_eig = std::chrono::steady_clock::now();
  std::vector<uint8_t> in_gc;
  std::vector<float> x(N, 0), y(N, 0), z(N, 0), vx(N, 0), vy(N, 0), vz(N, 0), mass(N, 1);
  std::vector<float> ex, ey, ez;
  uint32_t gc_cnt = use_eigen_seed ? compute_eigen_seed_3d(N, off, adj, events, in_gc, ex, ey, ez) : 0;
  // 파일 전체에서 <random>/mt19937 완전 제거 -> 단일 R₃ 저불일치 준난수(φ₃ ≈ 1.220744)
  const double phi3_g = 1.22074408460575947536;
  const double ra1 = 1.0 / phi3_g;
  const double ra2 = 1.0 / (phi3_g * phi3_g);
  const double ra3 = 1.0 / (phi3_g * phi3_g * phi3_g);
  uint64_t r3_seq = 1;
  auto r3_next = [&]() -> std::array<float, 3> {
    double k = double(r3_seq++);
    return {float(std::fmod(0.5 + ra1 * k, 1.0)),
            float(std::fmod(0.5 + ra2 * k, 1.0)),
            float(std::fmod(0.5 + ra3 * k, 1.0))};
  };
  for (uint32_t i = 0; i < N; ++i) {
    if (use_eigen_seed && !in_gc.empty() && in_gc[i]) { x[i] = ex[i]; y[i] = ey[i]; z[i] = ez[i]; }
    else {
      auto rv = r3_next();
      float th = rv[0] * float(2 * PI), ph = std::acos(2.0f * rv[1] - 1.0f);
      float r = std::cbrt(rv[2]) * 320.0f;
      x[i] = r * std::sin(ph) * std::cos(th);
      y[i] = r * std::sin(ph) * std::sin(th);
      z[i] = r * std::cos(ph);
    }
    // newton/pure 모드: 등가 원리 m_u = 1 + deg_hull[u] (작용-반작용 F_uv=-F_vu + a=F/m, sqrt(deg) 보정 0!)
    mass[i] = is_newton ? (1.0f + float(deg_hull[i]))
                        : (1.0f + 0.12f * std::log10(float(nodes[i].cited) + 1.0f));
  }
  double m_bb_tot = 0.0;
  for (uint32_t u : bb_list) m_bb_tot += mass[u];
  std::cout << "3D PPPM[" << ((argc >= 5) ? argv[4] : "sqrt-damp")
            << ", seed=" << rng_seed << "] init N=" << N
            << " (bb=" << n_bb << ", events=" << events.size()
            << ", gc=" << gc_cnt << ", M_bb=" << std::fixed << std::setprecision(0) << m_bb_tot
            << ", eig=" << std::setprecision(2)
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_eig).count()
            << "s)\n";

  // 2b) 산술·이산 기하학 가중치 전처리 (평균 1.0 정규화, 작용-반작용 F_uv=-F_vu 엄격 보존!)
  //   - effres: 유효저항 기반 대칭 컨덕턴스 c_u = 1/sqrt(1 + er[u]/p50)
  //   - ricci : 백본 유도 그래프의 정규화 포만-리치 곡률 kappa_F = (3*tri - du - dv + 4)/(du + dv + 4)
  std::vector<float> er_cond(N, 1.0f);
  float er_pair_norm = 1.0f;
  if (is_effres && use_er) {
    std::vector<float> nz_er;
    nz_er.reserve(bb_list.size());
    for (uint32_t u : bb_list) if (er[u] > 0.0f) nz_er.push_back(er[u]);
    float er_p50 = 1.803f;
    if (!nz_er.empty()) {
      std::sort(nz_er.begin(), nz_er.end());
      er_p50 = std::max(0.1f, nz_er[nz_er.size() / 2]);
    }
    for (uint32_t i = 0; i < N; ++i) {
      er_cond[i] = 1.0f / std::sqrt(1.0f + std::max(0.0f, er[i]) / er_p50);
    }
    double w_sum = 0.0; uint64_t w_cnt = 0;
    for (uint32_t u : bb_list) {
      for (uint64_t p = off[u]; p < off[u + 1]; ++p) {
        uint32_t v = adj[p]; if (!is_bb[v]) continue;
        w_sum += std::sqrt(er_cond[u] * er_cond[v]);
        w_cnt++;
      }
    }
    if (w_cnt > 0 && w_sum > 0.0) er_pair_norm = float(double(w_cnt) / w_sum);
    std::cout << "  [effres] er_p50=" << std::setprecision(3) << er_p50
              << " pair_norm=" << er_pair_norm << " edges=" << w_cnt << "\n";
  }

  // 백본 유도 그래프의 CSR 엣지별 포만-리치 곡률 가중치 (Stage 1 bb 전용)
  std::vector<uint64_t> ric_off;
  std::vector<uint32_t> ric_nbr;
  std::vector<float> ric_w;
  if (use_bb_weighted) {
    auto t_ric = std::chrono::steady_clock::now();
    std::vector<int32_t> bb_id(N, -1);
    for (size_t i = 0; i < bb_list.size(); ++i) bb_id[bb_list[i]] = int32_t(i);
    const size_t NB = bb_list.size();
    ric_off.assign(NB + 1, 0);
    std::vector<std::vector<uint32_t>> tmp_adj(NB);
    size_t tot_re = 0;
    for (size_t i = 0; i < NB; ++i) {
      uint32_t u = bb_list[i];
      auto& vec = tmp_adj[i];
      for (uint64_t p = off[u]; p < off[u + 1]; ++p) {
        uint32_t v = adj[p];
        int32_t bv = bb_id[v];
        if (bv >= 0 && uint32_t(bv) != uint32_t(i)) vec.push_back(uint32_t(bv));
      }
      std::sort(vec.begin(), vec.end());
      vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
      tot_re += vec.size();
    }
    ric_nbr.reserve(tot_re);
    ric_w.assign(tot_re, 1.0f);
    for (size_t i = 0; i < NB; ++i) {
      ric_off[i] = ric_nbr.size();
      ric_nbr.insert(ric_nbr.end(), tmp_adj[i].begin(), tmp_adj[i].end());
    }
    ric_off[NB] = ric_nbr.size();

    // 멀티스레드 2-포인터 교집합으로 삼각형 수 |△(u,v)| 및 정규화 포만-리치 곡률 계산
    std::vector<double> t_sum(n_threads, 0.0);
    std::vector<uint64_t> t_cnt(n_threads, 0);
    std::vector<std::thread> rpool;
    size_t chunk_r = (NB + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
      size_t s = t * chunk_r, e = std::min(NB, s + chunk_r);
      if (s >= e) break;
      rpool.emplace_back([&, t, s, e]() {
        double ls = 0.0; uint64_t lc = 0;
        for (size_t ui = s; ui < e; ++ui) {
          uint64_t ub = ric_off[ui], ue = ric_off[ui + 1];
          uint32_t du = uint32_t(ue - ub);
          for (uint64_t p = ub; p < ue; ++p) {
            uint32_t vi = ric_nbr[p];
            uint64_t vb = ric_off[vi], ve = ric_off[vi + 1];
            uint32_t dv = uint32_t(ve - vb);
            uint32_t tri = 0;
            uint64_t a = ub, b = vb;
            while (a < ue && b < ve) {
              if (ric_nbr[a] == ric_nbr[b]) { tri++; ++a; ++b; }
              else if (ric_nbr[a] < ric_nbr[b]) ++a;
              else ++b;
            }
            float w = 1.0f;
            if (is_arakelov) {
              // 아라켈로프(연속 ℝ³ × 비아르키메데스 세대·계보) 대칭 결합 가중치:
              //   1) Δyear 2진 세대 평가: 2^(-0.25 * floor(log2(1 + |y_u - y_v|)))
              //   2) 공통 이웃 계보 근접도: 0.55 + 0.45 * (tri + 1) / (min(du, dv) + 2)
              //   3) 유효저항 대칭 컨덕턴스: sqrt(c_u * c_v)
              uint32_t yu = nodes[bb_list[ui]].year, yv = nodes[bb_list[vi]].year;
              float dy_gen = 0.0f;
              if (yu > 0 && yv > 0) {
                uint32_t dy = (yu > yv) ? (yu - yv) : (yv - yu);
                dy_gen = std::floor(std::log2(1.0f + float(dy)));
              }
              float w_year = std::pow(2.0f, -0.25f * dy_gen);
              float tree_prox = (float(tri) + 1.0f) / (float(std::min(du, dv)) + 2.0f);
              float w_tree = 0.55f + 0.45f * std::min(1.0f, tree_prox);
              w = w_year * w_tree;
              if (is_effres && use_er) {
                w *= std::sqrt(er_cond[bb_list[ui]] * er_cond[bb_list[vi]]);
              }
            } else {
              float denom = float(du + dv) + 4.0f;
              float kappa_n = (3.0f * float(tri) - float(du + dv) + 4.0f) / denom;
              w = std::exp(1.2f * kappa_n);
              // effric 결합 모드: 포만-리치 곡률과 유효저항 대칭 컨덕턴스를 곱해 평균 1.0으로 통합 정규화
              if (is_effres && use_er) {
                w *= std::sqrt(er_cond[bb_list[ui]] * er_cond[bb_list[vi]]);
              }
            }
            ric_w[p] = w;
            ls += w; lc++;
          }
        }
        t_sum[t] = ls; t_cnt[t] = lc;
      });
    }
    for (auto& th : rpool) th.join();
    double ws = std::accumulate(t_sum.begin(), t_sum.end(), 0.0);
    uint64_t wc = std::accumulate(t_cnt.begin(), t_cnt.end(), uint64_t(0));
    float w_norm = (wc > 0 && ws > 0.0) ? float(double(wc) / ws) : 1.0f;
    for (float& w : ric_w) w *= w_norm;
    std::vector<float> samp;
    for (size_t k = 0; k < ric_w.size(); k += std::max<size_t>(1, ric_w.size() / 4096))
      samp.push_back(ric_w[k]);
    std::sort(samp.begin(), samp.end());
    std::cout << (is_arakelov ? "  [arakelov] bb_edges=" : "  [ricci] bb_edges=") << wc / 2 << " norm=" << std::setprecision(3) << w_norm
              << " w(p10=" << (samp.empty() ? 0 : samp[samp.size() / 10])
              << ", p50=" << (samp.empty() ? 0 : samp[samp.size() / 2])
              << ", p90=" << (samp.empty() ? 0 : samp[samp.size() * 9 / 10])
              << ") t=" << std::setprecision(2)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ric).count()
              << "s\n";
  }

  // 3) 게임 물리 루프: 32^3 원거리 FFT + Spatial Hash 근거리 + Fibonacci Support(u) 3D 평균 폭 + Sleeping!
  FarFft3D far_fft;
  DensityPressure64 dpress;
  SpatialHash3D shash;
  const auto fib_dirs = make_fibonacci_sphere(24);
  std::vector<float> hfx(N, 0), hfy(N, 0), hfz(N, 0);
  // 자기일관 국소 응력 텐서 I_u = (∑ w Δx Δxᵀ)/(∑ w)의 무대각합 정규화 성분 (Louvain 0%!)
  std::vector<float> is_xx(is_adelic_I ? N : 0, 0), is_yy(is_adelic_I ? N : 0, 0), is_zz(is_adelic_I ? N : 0, 0);
  std::vector<float> is_xy(is_adelic_I ? N : 0, 0), is_xz(is_adelic_I ? N : 0, 0), is_yz(is_adelic_I ? N : 0, 0);
  std::vector<float> i_snorm(is_adelic_I ? N : 0, 0), tau_u(is_adelic_I ? N : 0, 0);
  std::vector<std::vector<float>> tfx(is_unified ? 0 : n_threads, std::vector<float>(is_unified ? 0 : N, 0));
  std::vector<std::vector<float>> tfy(is_unified ? 0 : n_threads, std::vector<float>(is_unified ? 0 : N, 0));
  std::vector<std::vector<float>> tfz(is_unified ? 0 : n_threads, std::vector<float>(is_unified ? 0 : N, 0));
  struct HyperPush { uint32_t imin, imax; float fx, fy, fz; };
  std::vector<std::vector<HyperPush>> tpush(is_unified ? n_threads : 0);
  std::vector<uint8_t> sleep_cnt(N, 0);

  auto pfor = [&](size_t count, auto fn) {
    std::vector<std::thread> pool;
    size_t chunk = (count + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
      size_t s = t * chunk, e = std::min(count, s + chunk);
      if (s >= e) break;
      pool.emplace_back([s, e, &fn]() { for (size_t k = s; k < e; ++k) fn(k); });
    }
    for (auto& th : pool) th.join();
  };

  // Support(u) 기반 3D 볼록껍질 평균 폭 기울기 (Quickhull 0줄!)
  auto accum_support_hull = [&](const std::vector<uint8_t>& mask,
                                const std::vector<uint32_t>& targets,
                                float k_hull, int n_dirs, int step_rot,
                                bool use_ric_bb = false, float hooke_blend = 0.0f) {
    // 1) 직접 인용 k=2 (정확한 단위 인력 = Support(u)의 해석적 평균!)
    pfor(targets.size(), [&](size_t idx) {
      uint32_t u = targets[idx];
      float ux = x[u], uy = y[u], uz = z[u], sx = 0, sy = 0, sz = 0;
      float wsum_i = 0, rux = 0, ruy = 0, ruz = 0, dsum_i = 0;
      float qxx = 0, qyy = 0, qzz = 0, qxy = 0, qxz = 0, qyz = 0;
      if (use_ric_bb) {
        // Stage 1 백본 전용: 정규화 포만-리치 곡률 가중 단위 인력 (작용-반작용 대칭 유지!)
        for (uint64_t p = ric_off[idx]; p < ric_off[idx + 1]; ++p) {
          uint32_t v = bb_list[ric_nbr[p]];
          float dx = x[v] - ux, dy = y[v] - uy, dz = z[v] - uz;
          float d = std::sqrt(dx * dx + dy * dy + dz * dz + 1.0f);
          float kw = k_hull * ric_w[p];
          sx += (dx / d) * kw; sy += (dy / d) * kw; sz += (dz / d) * kw;
        }
      } else {
        for (uint64_t p = off[u]; p < off[u + 1]; ++p) {
          uint32_t v = adj[p]; if (!mask[v]) continue;
          float dx = x[v] - ux, dy = y[v] - uy, dz = z[v] - uz;
          float d = std::sqrt(dx * dx + dy * dy + dz * dz + 1.0f);
          float kw = is_effres ? (k_hull * er_pair_norm * std::sqrt(er_cond[u] * er_cond[v]))
                               : k_hull;
          // phase 상전이: hooke_blend=1이면 p=2 훅의 법칙(F ∝ d), 0이면 p=1 단위 Support(u) 인력!
          float shape = (hooke_blend > 0.0f) ? ((1.0f - hooke_blend) + hooke_blend * (d / 160.0f))
                                             : 1.0f;
          float fmag = (kw * shape) / d;
          sx += dx * fmag; sy += dy * fmag; sz += dz * fmag;
          if (is_adelic_I) {
            float iw = is_effres ? std::sqrt(er_cond[u] * er_cond[v]) : 1.0f;
            float ex_u = dx / d, ey_u = dy / d, ez_u = dz / d;
            wsum_i += iw;
            rux += iw * ex_u; ruy += iw * ey_u; ruz += iw * ez_u;
            dsum_i += iw * d;
            qxx += iw * dx * dx; qyy += iw * dy * dy; qzz += iw * dz * dz;
            qxy += iw * dx * dy; qxz += iw * dx * dz; qyz += iw * dy * dz;
          }
        }
      }
      hfx[u] = sx; hfy[u] = sy; hfz[u] = sz;
      if (is_adelic_I && wsum_i > 1e-6f) {
        float inv_w = 1.0f / wsum_i;
        float exx = qxx * inv_w, eyy = qyy * inv_w, ezz = qzz * inv_w;
        float exy = qxy * inv_w, exz = qxz * inv_w, eyz = qyz * inv_w;
        float tr3 = (exx + eyy + ezz) * (1.0f / 3.0f);
        float sxx = exx - tr3, syy = eyy - tr3, szz = ezz - tr3;
        float sn = std::sqrt(sxx * sxx + syy * syy + szz * szz +
                             2.0f * (exy * exy + exz * exz + eyz * eyz));
        float rlen = std::sqrt(rux * rux + ruy * ruy + ruz * ruz) * inv_w;
        float dmean = dsum_i * inv_w;
        // 양방향으로 길게 당겨지는 경계 다리 논문일수록 tau_u = (1 - |r_bar|) * d_mean 증가!
        tau_u[u] = std::max(0.0f, 1.0f - rlen) * dmean;
        is_xx[u] = sxx; is_yy[u] = syy; is_zz[u] = szz;
        is_xy[u] = exy; is_xz[u] = exz; is_yz[u] = eyz;
        i_snorm[u] = sn;
      }
    });

    if (!events.empty()) {
      // 스텝마다 회전된 Fibonacci Sphere 방향 M개 선택 (초반 SGD 탈출 + 후반 안정 수렴!)
      std::vector<std::array<float, 3>> dirs(n_dirs);
      double rot = step_rot * 0.61803398875 * PI;
      float ca = float(std::cos(rot)), sa = float(std::sin(rot));
      for (int m = 0; m < n_dirs; ++m) {
        const auto& b = fib_dirs[(m * (24 / std::max(1, n_dirs)) + step_rot) % 24];
        dirs[m] = {b[0] * ca - b[2] * sa, b[1], b[0] * sa + b[2] * ca};
      }
      const float w_dir = (k_hull * 1.15f) / float(n_dirs);
      const size_t ev_n = events.size(), chunk = (ev_n + n_threads - 1) / n_threads;
      if (is_unified) {
        std::vector<std::thread> pool;
        for (int t = 0; t < n_threads; ++t) {
          size_t s = t * chunk, e = std::min(ev_n, s + chunk);
          if (s >= e) { tpush[t].clear(); continue; }
          pool.emplace_back([&, t, s, e]() {
            auto& lp = tpush[t];
            lp.clear();
            lp.reserve((e - s) * size_t(n_dirs));
            for (size_t ei = s; ei < e; ++ei) {
              const auto& ev = events[ei];
              for (int m = 0; m < n_dirs; ++m) {
                float dx = dirs[m][0], dy = dirs[m][1], dz = dirs[m][2];
                float p_min = 1e30f, p_max = -1e30f;
                int i_min = -1, i_max = -1;
                for (uint32_t u : ev) {
                  float proj = x[u] * dx + y[u] * dy + z[u] * dz;
                  if (proj < p_min) { p_min = proj; i_min = int(u); }
                  if (proj > p_max) { p_max = proj; i_max = int(u); }
                }
                if (i_min >= 0 && i_max >= 0 && i_min != i_max) {
                  float ew = is_effres
                                 ? (w_dir * er_pair_norm *
                                    std::sqrt(er_cond[i_min] * er_cond[i_max]))
                                 : w_dir;
                  if (hooke_blend > 0.0f) {
                    float span = std::max(0.0f, p_max - p_min);
                    ew *= ((1.0f - hooke_blend) + hooke_blend * (span / 160.0f));
                  }
                  lp.push_back({uint32_t(i_min), uint32_t(i_max), dx * ew, dy * ew, dz * ew});
                }
              }
            }
          });
        }
        for (auto& th : pool) th.join();
        for (int t = 0; t < n_threads; ++t) {
          for (const auto& hp : tpush[t]) {
            hfx[hp.imin] += hp.fx; hfy[hp.imin] += hp.fy; hfz[hp.imin] += hp.fz;
            hfx[hp.imax] -= hp.fx; hfy[hp.imax] -= hp.fy; hfz[hp.imax] -= hp.fz;
          }
        }
      } else {
        std::vector<std::thread> pool;
        for (int t = 0; t < n_threads; ++t) {
          size_t s = t * chunk, e = std::min(ev_n, s + chunk);
          if (s >= e) break;
          pool.emplace_back([&, t, s, e]() {
            auto& lx = tfx[t]; auto& ly = tfy[t]; auto& lz = tfz[t];
            std::fill(lx.begin(), lx.end(), 0.0f);
            std::fill(ly.begin(), ly.end(), 0.0f);
            std::fill(lz.begin(), lz.end(), 0.0f);
            for (size_t ei = s; ei < e; ++ei) {
              const auto& ev = events[ei];
              for (int m = 0; m < n_dirs; ++m) {
                float dx = dirs[m][0], dy = dirs[m][1], dz = dirs[m][2];
                float p_min = 1e30f, p_max = -1e30f;
                int i_min = -1, i_max = -1;
                for (uint32_t u : ev) {
                  if (!mask[u]) continue;
                  float proj = x[u] * dx + y[u] * dy + z[u] * dz;
                  if (proj < p_min) { p_min = proj; i_min = int(u); }
                  if (proj > p_max) { p_max = proj; i_max = int(u); }
                }
                if (i_min >= 0 && i_max >= 0 && i_min != i_max) {
                  float ew = is_effres
                                 ? (w_dir * er_pair_norm *
                                    std::sqrt(er_cond[i_min] * er_cond[i_max]))
                                 : w_dir;
                  if (hooke_blend > 0.0f) {
                    float span = std::max(0.0f, p_max - p_min);
                    ew *= ((1.0f - hooke_blend) + hooke_blend * (span / 160.0f));
                  }
                  lx[i_max] -= dx * ew; ly[i_max] -= dy * ew; lz[i_max] -= dz * ew;
                  lx[i_min] += dx * ew; ly[i_min] += dy * ew; lz[i_min] += dz * ew;
                }
              }
            }
          });
        }
        for (auto& th : pool) th.join();
        pfor(targets.size(), [&](size_t idx) {
          uint32_t u = targets[idx];
          float sx = hfx[u], sy = hfy[u], sz = hfz[u];
          for (int t = 0; t < n_threads; ++t) { sx += tfx[t][u]; sy += tfy[t][u]; sz += tfz[t][u]; }
          hfx[u] = sx; hfy[u] = sy; hfz[u] = sz;
        });
      }
    }
    // newton 모드에서는 인위적 sqrt(deg) 감쇠를 완전히 끄고 순수 F_hull / mass[u]만 사용!
    if (!is_newton) {
      pfor(targets.size(), [&](size_t idx) {
        uint32_t u = targets[idx];
        float damp = 1.0f / std::sqrt(std::max(1.0f, float(deg_hull[u]) / 8.0f));
        hfx[u] *= damp; hfy[u] *= damp; hfz[u] *= damp;
      });
    }
  };

  // === Stage 1: PPPM + Support(u) 3D 수렴 ===
  auto t_s1 = std::chrono::steady_clock::now();
  const float ref_cell = 45.0f;
  const float k_far = is_newton
      ? float(360.0 / std::max(1000.0, m_bb_tot))
      : (1100.0f / std::max(1000.0f, float(bb_list.size())));
  const float k_press =
      !use_press ? 0.0f : (is_korteweg ? 9.5f : (is_pure3 ? 13.5f : (is_newton ? 22.0f : 18.0f)));
  const float k_near = is_newton ? 0.0f : 4.0f;
  const float k_hull = (argc >= 7) ? float(std::atof(argv[6])) : (is_newton ? 290.0f : 11.5f);
  const float grav = is_pure ? 0.0f : (is_newton ? 0.008f : 0.015f);
  uint32_t last_slept = 0;

  if (is_mera2) {
    mera2::run_mera2(bb_list, off, adj, events, mass, er_cond, er_pair_norm, rng_seed, k_hull,
                     abi_gamma, stress_beta, mera_kcap, mera_l0_it, n_threads,
                     far_fft, dpress, fib_dirs, x, y, z, tau_u);
  } else for (int step = 0; step < iters_bb; ++step) {
    auto t_st0 = std::chrono::steady_clock::now();
    float ox = 0, oy = 0, oz = 0, fcell = 1;
    far_fft.compute(bb_list, x, y, z, mass, ox, oy, oz, fcell);
    auto t_st1 = std::chrono::steady_clock::now();
    if (use_press && !is_var) dpress.build(bb_list, x, y, z, mass, is_newton, use_smooth_gauss, kort_kappa);
    float tidal_eps_dyn = 0.12f;
    if (is_tidalk) {
      double ts = 0.0; int tc = 0;
      for (int iz = 4; iz < 28; iz += 4)
        for (int iy = 4; iy < 28; iy += 4)
          for (int ix = 4; ix < 28; ix += 4) {
            float tx0 = (ix + 0.5f) * fcell + ox, ty0 = (iy + 0.5f) * fcell + oy, tz0 = (iz + 0.5f) * fcell + oz;
            float dummyx = 0, dummyy = 0, dummyz = 0, tv = 0;
            far_fft.sample_tidal_apply(tx0, ty0, tz0, ox, oy, oz, 1.0f / fcell, dummyx, dummyy, dummyz, 0.0f, 1.0f, &tv);
            ts += tv; tc++;
          }
      tidal_eps_dyn = std::max(1e-6f, float((ts / std::max(1, tc)) * 0.25));
    }
    float stress_eps_dyn = 1.0f;
    if (is_adelic_I) {
      double ss = 0.0; size_t sc = 0;
      for (size_t k = 0; k < bb_list.size(); k += 16) { ss += i_snorm[bb_list[k]]; sc++; }
      stress_eps_dyn = std::max(1e-4f, float((ss / std::max<size_t>(1, sc)) * 0.25));
    }
    float tau_ref_dyn = 50.0f;
    if (is_tau_shield || is_var) {
      double ts = 0.0; size_t tc = 0;
      for (size_t k = 0; k < bb_list.size(); k += 16) { ts += tau_u[bb_list[k]]; tc++; }
      tau_ref_dyn = std::max(1.0f, float(ts / std::max<size_t>(1, tc)));
    }
    if (is_var) {
      double ts = 0.0; int tc = 0;
      for (int iz = 4; iz < 28; iz += 4)
        for (int iy = 4; iy < 28; iy += 4)
          for (int ix = 4; ix < 28; ix += 4) {
            float tx0 = (ix + 0.5f) * fcell + ox, ty0 = (iy + 0.5f) * fcell + oy, tz0 = (iz + 0.5f) * fcell + oz;
            float dx0 = 0, dy0 = 0, dz0 = 0, tv = 0;
            far_fft.sample_tidal_apply(tx0, ty0, tz0, ox, oy, oz, 1.0f / fcell, dx0, dy0, dz0, 0.0f, 1.0f, &tv);
            ts += tv; tc++;
          }
      float tmean = std::max(1e-4f, float(ts / std::max(1, tc)));
      // 첫 스텝은 tau_u가 0이므로 자동으로 순수 조석 변분에서 시작하고 이후 자기일관 결합
      dpress.build_variational(bb_list, x, y, z, mass, tau_u, tau_ref_dyn,
                               far_fft, ox, oy, oz, 1.0f / fcell, tmean * tmean * 0.25f,
                               abi_gamma, (step == 0 ? 0.0f : stress_beta));
    }
    auto t_st2 = std::chrono::steady_clock::now();
    float inv_fc = 1.0f / fcell;
    // 물리 공간 확대에 맞춰 원거리 척력이 1/r 감쇠하도록 보정 (평형 반경 형성)
    float far_scale = ref_cell / std::max(8.0f, fcell);
    float eff_k_far = k_far * far_scale;
    // pure 모드에서는 어닐링·냉각·슬리핑·방향수 스케줄을 전부 끄고 상수 법칙만 적용
    float rep_anneal = is_pure ? 1.0f
                               : ((step < 35) ? (0.35f + 0.65f * (float(step) / 35.0f)) : 1.0f);
    if (!is_newton) shash.build(N, bb_list, x, y, z, std::max(14.0f, fcell * 0.72f));

    int n_dirs = is_pure ? 12 : ((step >= iters_bb - 35) ? 16 : 8);
    // phase 모드: 초반 45스텝(phase80: 80스텝) p=2(볼록 훅의 법칙) -> 20스텝 연속 상전이 -> 후반 p=1(korteweg0 응축)
    float hb = 0.0f;
    if (is_phase) {
      const int p2_end = is_phase80 ? 80 : 45;
      hb = (step < p2_end) ? 1.0f
                           : ((step < p2_end + 20) ? (1.0f - float(step - p2_end) / 20.0f) : 0.0f);
    }
    accum_support_hull(is_bb, bb_list, k_hull, n_dirs, step, use_bb_weighted, hb);
    auto t_st3 = std::chrono::steady_clock::now();

    float prog = float(step) / std::max(1, iters_bb);
    float cool = is_pure ? 1.0f : (1.0f - prog * 0.62f);
    // newton 모드에서는 비리얼 열속도가 너무 빨리 죽지 않도록 초반 감쇠를 완화(0.84 -> 0.70)
    // pure 모드에서는 일정한 허블 마찰(0.78) 하나만 유지
    float v_damp = is_pure ? 0.78f : (is_newton ? (0.84f - 0.14f * prog) : 0.70f);
    float max_d = is_pure ? 45.0f : (38.0f * cool + 2.5f);
    bool allow_sleep = !is_pure && (step > iters_bb * 0.62f);
    bool log_step = ((step + 1) % 35 == 0 || step == 0 || step == iters_bb - 1);
    std::vector<double> tf_far(log_step ? n_threads : 0, 0),
        tf_near(log_step ? n_threads : 0, 0),
        tf_hull(log_step ? n_threads : 0, 0),
        tf_grav(log_step ? n_threads : 0, 0),
        tf_snorm(log_step ? n_threads : 0, 0);

    size_t chunk_bb = (bb_list.size() + n_threads - 1) / n_threads;
    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; ++t) {
      size_t s = t * chunk_bb, e = std::min(bb_list.size(), s + chunk_bb);
      if (s >= e) break;
      pool.emplace_back([&, t, s, e]() {
        double sf = 0, sn = 0, sh = 0, sg = 0, s_tn = 0;
        for (size_t idx = s; idx < e; ++idx) {
          uint32_t u = bb_list[idx];
          if (allow_sleep && sleep_cnt[u] >= 4) continue;
          float rfx = 0, rfy = 0, rfz = 0, nfx = 0, nfy = 0, nfz = 0, pfx = 0, pfy = 0, pfz = 0;
          far_fft.sample(x[u], y[u], z[u], ox, oy, oz, inv_fc, rfx, rfy, rfz);
          if (use_press) {
            if (is_tentri) {
              float snv = 0;
              dpress.query_tensor_trilinear(x[u], y[u], z[u], pfx, pfy, pfz, abi_gamma, 0.12f,
                                            log_step ? &snv : nullptr);
              s_tn += snv;
            } else if (is_tidalk) {
              dpress.query_force_trilinear(x[u], y[u], z[u], pfx, pfy, pfz);
              float tnv = 0;
              // scale-free eps: 거시적 FFT 조석 노름 크기(~far_field 평균*1e-2)에 자동 맞춤
              float t_eps = tidal_eps_dyn;
              far_fft.sample_tidal_apply(x[u], y[u], z[u], ox, oy, oz, inv_fc, pfx, pfy, pfz,
                                         abi_gamma, t_eps, log_step ? &tnv : nullptr);
              s_tn += tnv;
              if (is_tau_shield) {
                float shield = 1.0f / (1.0f + stress_beta * (tau_u[u] / tau_ref_dyn));
                pfx *= shield; pfy *= shield; pfz *= shield;
              } else if (is_adelic_I && i_snorm[u] > 1e-6f) {
                // 자기일관 아델릭 응력 텐서: 다리 축(I_u^dev > 0) 압력 유지/확장, 측면(I_u^dev < 0) 압력 억제!
                // 양의 정부호 조건: stress_beta <= 0.72
                float wi = stress_beta / (i_snorm[u] + stress_eps_dyn);
                float bx = pfx, by = pfy, bz = pfz;
                pfx = bx + wi * (is_xx[u] * bx + is_xy[u] * by + is_xz[u] * bz);
                pfy = by + wi * (is_xy[u] * bx + is_yy[u] * by + is_yz[u] * bz);
                pfz = bz + wi * (is_xz[u] * bx + is_yz[u] * by + is_zz[u] * bz);
              }
            } else if (is_korteweg) {
              dpress.query_force_trilinear(x[u], y[u], z[u], pfx, pfy, pfz);
            } else if (is_tensor) {
              float snv = 0;
              dpress.query_tensor_force(x[u], y[u], z[u], pfx, pfy, pfz, tensor_gamma, 0.12f,
                                        log_step ? &snv : nullptr);
              s_tn += snv;
            } else {
              dpress.query_force(x[u], y[u], z[u], pfx, pfy, pfz);
            }
          }
          if (!is_newton) shash.query_force(u, x, y, z, mass, nfx, nfy, nfz);
          float inv_m = is_newton ? (1.0f / mass[u]) : 1.0f;
          // 등가 원리: 장거리장·압력·중력은 질량이 소거되고, Support(u) 인력은 F/m 가속도가 됨!
          float px = rfx * eff_k_far * rep_anneal;
          float py = rfy * eff_k_far * rep_anneal;
          float pz = rfz * eff_k_far * rep_anneal;
          float qx = (nfx * k_near + pfx * k_press) * rep_anneal;
          float qy = (nfy * k_near + pfy * k_press) * rep_anneal;
          float qz = (nfz * k_near + pfz * k_press) * rep_anneal;
          float ax_att = hfx[u] * inv_m, ay_att = hfy[u] * inv_m, az_att = hfz[u] * inv_m;
          float gx = -x[u] * grav, gy = -y[u] * grav, gz = -z[u] * grav;
          if (log_step) {
            sf += std::sqrt(px * px + py * py + pz * pz);
            sn += std::sqrt(qx * qx + qy * qy + qz * qz);
            sh += std::sqrt(ax_att * ax_att + ay_att * ay_att + az_att * az_att);
            sg += std::sqrt(gx * gx + gy * gy + gz * gz);
          }
          float fx = px + qx + gx + ax_att;
          float fy = py + qy + gy + ay_att;
          float fz = pz + qz + gz + az_att;
          vx[u] = (vx[u] + fx * 0.34f * cool) * v_damp;
          vy[u] = (vy[u] + fy * 0.34f * cool) * v_damp;
          vz[u] = (vz[u] + fz * 0.34f * cool) * v_damp;
          float spd = std::sqrt(vx[u] * vx[u] + vy[u] * vy[u] + vz[u] * vz[u]);
          if (spd > max_d) { float sc_v = max_d / spd; vx[u] *= sc_v; vy[u] *= sc_v; vz[u] *= sc_v; spd = max_d; }
          x[u] += vx[u]; y[u] += vy[u]; z[u] += vz[u];
          if (allow_sleep && spd < 0.25f) sleep_cnt[u]++;
          else sleep_cnt[u] = 0;
        }
        if (log_step) {
          tf_far[t] = sf; tf_near[t] = sn; tf_hull[t] = sh; tf_grav[t] = sg; tf_snorm[t] = s_tn;
        }
      });
    }
    for (auto& th : pool) th.join();

    if (log_step) {
      last_slept = 0;
      for (uint32_t u : bb_list) if (sleep_cnt[u] >= 4) last_slept++;
      double denom = std::max(1.0, double(bb_list.size() - last_slept));
      double mf = std::accumulate(tf_far.begin(), tf_far.end(), 0.0) / denom;
      double mn = std::accumulate(tf_near.begin(), tf_near.end(), 0.0) / denom;
      double mh = std::accumulate(tf_hull.begin(), tf_hull.end(), 0.0) / denom;
      double mg = std::accumulate(tf_grav.begin(), tf_grav.end(), 0.0) / denom;
      std::cout << "  [3D Stage 1] step " << (step + 1) << "/" << iters_bb
                << " slept=" << last_slept << " cell=" << std::setprecision(1) << fcell
                << " |F|(far=" << mf << ",near=" << mn << ",hull=" << mh << ",grav=" << mg << ")";
      if (is_tensor || is_tentri || is_tidalk) {
        double msn = std::accumulate(tf_snorm.begin(), tf_snorm.end(), 0.0) / denom;
        std::cout << (is_tidalk ? " |T|=" : " |S|=") << std::setprecision(2) << msn;
      }
      auto t_st4 = std::chrono::steady_clock::now();
      auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
      std::cout << " t=" << std::setprecision(2)
                << std::chrono::duration<double>(t_st4 - t_s1).count()
                << "s (fft=" << int(ms(t_st0, t_st1)) << "ms prs=" << int(ms(t_st1, t_st2))
                << "ms hull=" << int(ms(t_st2, t_st3)) << "ms int=" << int(ms(t_st3, t_st4)) << "ms)\n";
    }
  }

  // === Stage 2: 3D 무게중심 잔차 부착 + 12스텝 가속 국소 이완 ===
  double bcx = 0, bcy = 0, bcz = 0;
  for (uint32_t u : bb_list) { bcx += x[u]; bcy += y[u]; bcz += z[u]; }
  bcx /= bb_list.size(); bcy /= bb_list.size(); bcz /= bb_list.size();
  std::vector<float> brs;
  for (uint32_t u : bb_list)
    brs.push_back(std::sqrt((x[u] - float(bcx)) * (x[u] - float(bcx)) +
                            (y[u] - float(bcy)) * (y[u] - float(bcy)) +
                            (z[u] - float(bcz)) * (z[u] - float(bcz))));
  std::sort(brs.begin(), brs.end());
  float bb_r95 = brs[size_t(brs.size() * 0.95)];
  float jitter = std::max(8.0f, bb_r95 * 0.016f);

  std::vector<uint8_t> placed = is_bb;
  std::vector<uint32_t> rest, active = bb_list, unplaced;
  for (uint32_t i = 0; i < N; ++i) if (!placed[i] && deg_hull[i] > 0) unplaced.push_back(i);
  for (int pass = 0; pass < 4 && !unplaced.empty(); ++pass) {
    std::vector<uint32_t> next_u, newly;
    for (uint32_t i : unplaced) {
      double sx = 0, sy = 0, sz = 0; int cnt = 0;
      for (uint64_t p = off[i]; p < off[i + 1]; ++p) {
        uint32_t v = adj[p];
        if (placed[v]) { sx += x[v]; sy += y[v]; sz += z[v]; cnt++; }
      }
      for (uint32_t v : extra_adj[i]) {
        if (placed[v]) { sx += x[v]; sy += y[v]; sz += z[v]; cnt++; }
      }
      if (cnt > 0) {
        auto rv = r3_next();
        float th = rv[0] * float(2 * PI), ph = std::acos(2.0f * rv[1] - 1.0f);
        float jr = jitter * (0.3f + rv[2]);
        x[i] = float(sx / cnt) + jr * std::sin(ph) * std::cos(th);
        y[i] = float(sy / cnt) + jr * std::sin(ph) * std::sin(th);
        z[i] = float(sz / cnt) + jr * std::cos(ph);
        newly.push_back(i);
      } else next_u.push_back(i);
    }
    if (newly.empty()) break;
    for (uint32_t i : newly) { placed[i] = 1; rest.push_back(i); active.push_back(i); }
    unplaced.swap(next_u);
  }
  // 고아 별은 3D 구형 외곽 헤일로
  for (uint32_t i = 0; i < N; ++i) {
    if (placed[i]) continue;
    auto rv = r3_next();
    float th = rv[0] * float(2 * PI), ph = std::acos(2.0f * rv[1] - 1.0f);
    float rad = bb_r95 * (1.06f + 0.14f * std::cbrt(rv[2]));
    x[i] = float(bcx) + rad * std::sin(ph) * std::cos(th);
    y[i] = float(bcy) + rad * std::sin(ph) * std::sin(th);
    z[i] = float(bcz) + rad * std::cos(ph);
  }

  double m_all_tot = 0.0;
  for (uint32_t u : active) m_all_tot += mass[u];
  const float k_far_all = is_newton
      ? float(360.0 / std::max(1000.0, m_all_tot))
      : (1100.0f / std::max(1000.0f, float(active.size())));
  const int s2_iters = is_unified ? 0 : ((N > 300000) ? 6 : 12);
  for (int step = 0; step < s2_iters; ++step) {
    float ox = 0, oy = 0, oz = 0, fcell = 1;
    far_fft.compute(active, x, y, z, mass, ox, oy, oz, fcell);
    if (use_press) dpress.build(active, x, y, z, mass, is_newton, use_smooth_gauss, kort_kappa);
    float inv_fc = 1.0f / fcell;
    float eff_k_far_all = k_far_all * (ref_cell / std::max(8.0f, fcell));
    accum_support_hull(placed, rest, k_hull, 6, step);
    float cool = is_pure ? 1.0f : (0.55f * (1.0f - float(step) / float(s2_iters + 1)));
    pfor(rest.size(), [&](size_t idx) {
      uint32_t u = rest[idx];
      float rfx = 0, rfy = 0, rfz = 0, pfx = 0, pfy = 0, pfz = 0;
      far_fft.sample(x[u], y[u], z[u], ox, oy, oz, inv_fc, rfx, rfy, rfz);
      if (use_press) {
        if (is_korteweg) dpress.query_force_trilinear(x[u], y[u], z[u], pfx, pfy, pfz);
        else if (is_tensor) dpress.query_tensor_force(x[u], y[u], z[u], pfx, pfy, pfz, tensor_gamma);
        else dpress.query_force(x[u], y[u], z[u], pfx, pfy, pfz);
      }
      float inv_m = is_newton ? (1.0f / mass[u]) : 1.0f;
      float fx = rfx * eff_k_far_all + pfx * (k_press * 0.7f) - x[u] * grav + hfx[u] * inv_m;
      float fy = rfy * eff_k_far_all + pfy * (k_press * 0.7f) - y[u] * grav + hfy[u] * inv_m;
      float fz = rfz * eff_k_far_all + pfz * (k_press * 0.7f) - z[u] * grav + hfz[u] * inv_m;
      vx[u] = (vx[u] + fx * (is_pure ? 0.34f : 0.25f) * cool) * (is_pure ? 0.78f : 0.65f);
      vy[u] = (vy[u] + fy * (is_pure ? 0.34f : 0.25f) * cool) * (is_pure ? 0.78f : 0.65f);
      vz[u] = (vz[u] + fz * (is_pure ? 0.34f : 0.25f) * cool) * (is_pure ? 0.78f : 0.65f);
      float spd = std::sqrt(vx[u] * vx[u] + vy[u] * vy[u] + vz[u] * vz[u]);
      float md = std::max(jitter * 0.8f, 18.0f) * cool + 1.5f;
      if (spd > md) { float s = md / spd; vx[u] *= s; vy[u] *= s; vz[u] *= s; }
      x[u] += vx[u]; y[u] += vy[u]; z[u] += vz[u];
    });
  }

  // 4) 중심 이동 및 [-1000, +1000] 정규화 (r98 기준 -> 1개 이상치 압축 방지)
  double mx = 0, my = 0, mz = 0;
  for (uint32_t i : active) { mx += x[i]; my += y[i]; mz += z[i]; }
  mx /= active.size(); my /= active.size(); mz /= active.size();
  std::vector<float> rads; rads.reserve(active.size());
  for (uint32_t i : active) {
    rads.push_back(std::sqrt((x[i] - float(mx)) * (x[i] - float(mx)) +
                             (y[i] - float(my)) * (y[i] - float(my)) +
                             (z[i] - float(mz)) * (z[i] - float(mz))));
  }
  std::sort(rads.begin(), rads.end());
  float sc = 860.0f / std::max(1.0f, rads[size_t(rads.size() * 0.98)]);
  for (uint32_t i = 0; i < N; ++i) {
    x[i] = std::clamp((x[i] - float(mx)) * sc, -999.0f, 999.0f);
    y[i] = std::clamp((y[i] - float(my)) * sc, -999.0f, 999.0f);
    z[i] = std::clamp((z[i] - float(mz)) * sc, -999.0f, 999.0f);
  }

  // 5) 최종 아델릭 장력: unified_var에서는 Louvain·dom 참조 0%인 자기일관 물리 응력 τ_u로 완전 통일!
  //    (검증용 사후 Louvain T_cross 상관계수만 콘솔 로그로 별도 출력)
  std::vector<uint8_t> louvain_tcross_q(N, 0);
  std::vector<uint8_t> adelic_q(N, 0);
  uint32_t n_ad_high = 0;
  for (uint32_t u = 0; u < N; ++u) {
    uint64_t b = off[u], e = off[u + 1];
    if (b == e) continue;
    uint32_t tot = 0, mis = 0;
    if (has_louvain) {
      if (comm[u] < 0) continue;
      for (uint64_t p = b; p < e; ++p) {
        uint32_t v = adj[p];
        if (comm[v] < 0) continue;
        tot++;
        if (comm[v] != comm[u]) mis++;
      }
    } else if (nodes[u].dom != 0) {
      for (uint64_t p = b; p < e; ++p) {
        uint32_t v = adj[p];
        if (nodes[v].dom == 0) continue;
        tot++;
        if (nodes[v].dom != nodes[u].dom) mis++;
      }
    }
    if (tot >= 2) {
      adelic_q[u] = uint8_t(std::min(255u, (mis * 255u) / tot));
      if (adelic_q[u] >= 51) n_ad_high++;  // >= 20% 경계 논문 수
    }
  }
  if (is_var) {
    louvain_tcross_q = adelic_q;
    // 최종 좌표 위에서 무`conf` 물리 응력 τ_∞(u) = (1-R_u)·d̄_u 와 표준 Watts-Strogatz 군집계수 보수 (1 - C_u)를
    // 결합한 대등·무포화 불변량 log1p(τ_∞/p50_∞) + log1p((1-C_u)/p50_c) -> [0, 255]를 산출한다.
    // (Louvain·dom·컷오프·부스트 0%, 스무딩 상수 3 제거)
    std::vector<float> final_tau(N, 0.0f), om_c(N, 0.0f);
    std::vector<uint32_t> s_adj = adj;
    {
      const uint32_t ch = (N + uint32_t(n_threads) - 1u) / uint32_t(n_threads);
      std::vector<std::thread> pl;
      for (int t = 0; t < n_threads; ++t) {
        uint32_t s0 = uint32_t(t) * ch, e0 = std::min(N, s0 + ch);
        if (s0 < e0) pl.emplace_back([&, s0, e0]() {
          for (uint32_t u = s0; u < e0; ++u) std::sort(s_adj.begin() + off[u], s_adj.begin() + off[u + 1]);
        });
      }
      for (auto& th : pl) th.join();
    }
    {
      const size_t ch = (bb_list.size() + size_t(n_threads) - 1) / size_t(n_threads);
      std::vector<std::thread> pl;
      for (int t = 0; t < n_threads; ++t) {
        size_t s0 = size_t(t) * ch, e0 = std::min(bb_list.size(), s0 + ch);
        if (s0 < e0) pl.emplace_back([&, s0, e0]() {
          for (size_t i = s0; i < e0; ++i) {
            uint32_t u = bb_list[i];
            uint64_t ub = off[u], ue = off[u + 1];
            uint32_t nd = uint32_t(ue - ub);
            if (nd < 2) continue;
            float ux = x[u], uy = y[u], uz = z[u];
            double ws = 0, rx = 0, ry = 0, rz = 0, ds = 0;
            uint64_t tri_sum = 0;
            for (uint64_t p = ub; p < ue; ++p) {
              uint32_t v = s_adj[p];
              float dx = x[v] - ux, dy = y[v] - uy, dz = z[v] - uz;
              float d = std::sqrt(dx * dx + dy * dy + dz * dz + 1.0f);
              float iw = is_effres ? std::sqrt(er_cond[u] * er_cond[v]) : 1.0f;
              ws += iw; rx += iw * (dx / d); ry += iw * (dy / d); rz += iw * (dz / d);
              ds += iw * d;
              uint64_t vb = off[v], ve = off[v + 1];
              uint64_t a = ub, b = vb;
              while (a < ue && b < ve) {
                if (s_adj[a] == s_adj[b]) { tri_sum++; ++a; ++b; }
                else if (s_adj[a] < s_adj[b]) ++a;
                else ++b;
              }
            }
            if (ws > 1e-6) {
              float rl = float(std::sqrt(rx * rx + ry * ry + rz * rz) / ws);
              final_tau[u] = std::max(0.0f, 1.0f - rl) * float(ds / ws);
              double cu = double(tri_sum) / (double(nd) * double(nd - 1u));
              om_c[u] = float(std::max(0.0, 1.0 - std::min(1.0, cu)));
            }
          }
        });
      }
      for (auto& th : pl) th.join();
    }
    std::vector<float> pos_taus, pos_omc;
    pos_taus.reserve(bb_list.size()); pos_omc.reserve(bb_list.size());
    for (uint32_t u : bb_list) {
      if (final_tau[u] > 0.0f) pos_taus.push_back(final_tau[u]);
      if (om_c[u] > 0.0f) pos_omc.push_back(om_c[u]);
    }
    // 비지도 MERA p=2 Bruhat-Tits 이진 축약 트리의 LCA 높이 평가(LCA_h = log2 d_2 + H + 1) 계산
    // (외부 라벨 0%, 강삼각부등식 위반 0건, 기존 rng_seed 단일 재사용)
    std::vector<float> lca_h(N, 0.0f);
    {
      const uint32_t NB = uint32_t(bb_list.size());
      std::vector<uint32_t> g2l(N, UINT32_MAX);
      for (uint32_t i = 0; i < NB; ++i) g2l[bb_list[i]] = i;
      struct TreeLv { uint32_t N = 0; std::vector<uint64_t> off; std::vector<uint32_t> adj; std::vector<float> ew, mass; };
      TreeLv cur;
      cur.N = NB; cur.off.assign(NB + 1, 0); cur.mass.resize(NB);
      uint64_t ecur = 0;
      for (uint32_t i = 0; i < NB; ++i) {
        uint32_t g = bb_list[i]; cur.off[i] = ecur;
        cur.mass[i] = 1.0f + float(off[g + 1] - off[g]);
        ecur += (off[g + 1] - off[g]);
      }
      cur.off[NB] = ecur; cur.adj.resize(ecur); cur.ew.resize(ecur);
      for (uint32_t i = 0; i < NB; ++i) {
        uint32_t g = bb_list[i]; uint64_t dst = cur.off[i];
        for (uint64_t p = off[g]; p < off[g + 1]; ++p) {
          uint32_t gv = adj[p];
          cur.adj[dst] = g2l[gv];
          cur.ew[dst] = is_effres ? std::sqrt(er_cond[g] * er_cond[gv]) : 1.0f;
          dst++;
        }
      }
      std::vector<std::vector<uint32_t>> tree_par;
      for (int lv = 0; cur.N > 2 && lv < 28; ++lv) {
        std::vector<uint32_t> ord(cur.N); std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
          if (cur.mass[a] != cur.mass[b]) return cur.mass[a] < cur.mass[b];
          return ((a ^ (rng_seed + uint32_t(lv))) * 2654435761u) <
                 ((b ^ (rng_seed + uint32_t(lv))) * 2654435761u);
        });
        std::vector<uint32_t> mp(cur.N, UINT32_MAX); uint32_t nc = 0;
        for (uint32_t u : ord) {
          if (mp[u] != UINT32_MAX) continue;
          uint32_t best = UINT32_MAX; float bsc = -1.0f;
          float ismu = 1.0f / std::sqrt(std::max(1.0f, cur.mass[u]));
          for (uint64_t p = cur.off[u]; p < cur.off[u + 1]; ++p) {
            uint32_t v = cur.adj[p];
            if (v == u || mp[v] != UINT32_MAX) continue;
            float scv = cur.ew[p] * ismu / std::sqrt(std::max(1.0f, cur.mass[v]));
            if (scv > bsc) { bsc = scv; best = v; }
          }
          uint32_t cid = nc++; mp[u] = cid; if (best != UINT32_MAX) mp[best] = cid;
        }
        if (nc >= cur.N) break;
        tree_par.push_back(mp);
        TreeLv nxt; nxt.N = nc; nxt.mass.assign(nc, 0.0f);
        for (uint32_t u = 0; u < cur.N; ++u) nxt.mass[mp[u]] += cur.mass[u];
        std::vector<std::vector<uint32_t>> mem(nc);
        for (uint32_t u = 0; u < cur.N; ++u) mem[mp[u]].push_back(u);
        std::vector<std::vector<std::pair<uint32_t, float>>> rows(nc);
        const uint32_t ch = (nc + uint32_t(n_threads) - 1u) / uint32_t(n_threads);
        std::vector<std::thread> pl;
        for (int t = 0; t < n_threads; ++t) {
          uint32_t s0 = uint32_t(t) * ch, e0 = std::min(nc, s0 + ch);
          if (s0 < e0) pl.emplace_back([&, s0, e0]() {
            for (uint32_t c = s0; c < e0; ++c) {
              std::vector<std::pair<uint32_t, float>> tmp;
              for (uint32_t u : mem[c]) for (uint64_t p = cur.off[u]; p < cur.off[u + 1]; ++p) {
                uint32_t cv = mp[cur.adj[p]]; if (cv != c) tmp.push_back({cv, cur.ew[p]});
              }
              if (tmp.empty()) continue;
              std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
              auto& dst = rows[c]; dst.reserve(tmp.size());
              uint32_t pv = tmp[0].first; float ws = tmp[0].second;
              for (size_t k = 1; k < tmp.size(); ++k) {
                if (tmp[k].first == pv) ws += tmp[k].second;
                else { dst.push_back({pv, ws}); pv = tmp[k].first; ws = tmp[k].second; }
              }
              dst.push_back({pv, ws});
            }
          });
        }
        for (auto& th : pl) th.join();
        nxt.off.assign(nc + 1, 0); uint64_t tot = 0;
        for (uint32_t c = 0; c < nc; ++c) { nxt.off[c] = tot; tot += rows[c].size(); }
        nxt.off[nc] = tot; nxt.adj.resize(tot); nxt.ew.resize(tot);
        for (uint32_t c = 0; c < nc; ++c) {
          uint64_t p = nxt.off[c];
          for (const auto& pr : rows[c]) { nxt.adj[p] = pr.first; nxt.ew[p] = pr.second; p++; }
        }
        cur = std::move(nxt);
      }
      const int H = int(tree_par.size());
      std::vector<std::vector<uint32_t>> anc(H + 1, std::vector<uint32_t>(NB));
      std::iota(anc[0].begin(), anc[0].end(), 0);
      for (int h = 0; h < H; ++h) for (uint32_t i = 0; i < NB; ++i) anc[h + 1][i] = tree_par[h][anc[h][i]];
      const uint32_t ch = (NB + uint32_t(n_threads) - 1u) / uint32_t(n_threads);
      std::vector<std::thread> pl;
      for (int t = 0; t < n_threads; ++t) {
        uint32_t s0 = uint32_t(t) * ch, e0 = std::min(NB, s0 + ch);
        if (s0 < e0) pl.emplace_back([&, s0, e0]() {
          for (uint32_t i = s0; i < e0; ++i) {
            uint32_t g = bb_list[i]; uint64_t ub = off[g], ue = off[g + 1];
            uint32_t nd = uint32_t(ue - ub);
            if (nd < 2) continue;
            double sh = 0.0;
            for (uint64_t p = ub; p < ue; ++p) {
              uint32_t lv = g2l[adj[p]];
              int lo = 0, hi = H + 1;
              while (lo < hi) {
                int m = (lo + hi) >> 1;
                if (m <= H && anc[m][i] == anc[m][lv]) hi = m; else lo = m + 1;
              }
              sh += lo;
            }
            lca_h[g] = float(sh / nd);
          }
        });
      }
      for (auto& th : pl) th.join();
    }
    std::vector<float> pos_h;
    pos_h.reserve(bb_list.size());
    for (uint32_t u : bb_list) if (lca_h[u] > 0.0f) pos_h.push_back(lca_h[u]);
    std::sort(pos_taus.begin(), pos_taus.end());
    std::sort(pos_omc.begin(), pos_omc.end());
    std::sort(pos_h.begin(), pos_h.end());
    float p50 = pos_taus.empty() ? 1.0f : std::max(1e-3f, pos_taus[pos_taus.size() / 2]);
    float p98 = pos_taus.empty() ? 1.0f : std::max(1.0f, pos_taus[size_t(pos_taus.size() * 0.98)]);
    float t_max = pos_taus.empty() ? p50 : std::max(p50, pos_taus.back());
    float p50_c = pos_omc.empty() ? 1.0f : std::max(1e-6f, pos_omc[pos_omc.size() / 2]);
    float p50_h = pos_h.empty() ? 1.0f : std::max(1e-6f, pos_h[pos_h.size() / 2]);
    std::vector<float> phi_comb(N, 0.0f);
    float phi_max = 1e-6f;
    for (uint32_t u : bb_list) {
      if (deg[u] < 2) continue;
      // 삼중 무상수 불변량: ℝ³ 응력 × Watts-Strogatz (1-C_u) × MERA p=2 Bruhat-Tits 평가(LCA_h)
      float pv = std::log1p(final_tau[u] / p50) + std::log1p(om_c[u] / p50_c) +
                 std::log1p(lca_h[u] / p50_h);
      phi_comb[u] = pv;
      if (pv > phi_max) phi_max = pv;
    }
    std::fill(adelic_q.begin(), adelic_q.end(), 0);
    n_ad_high = 0;
    uint32_t n_ad_sat = 0;
    for (uint32_t u : bb_list) {
      float norm = phi_comb[u] / phi_max;
      int qv = int(std::clamp(std::round(norm * 255.0f), 0.0f, 255.0f));
      adelic_q[u] = uint8_t(qv);
      if (qv >= 51) n_ad_high++;
      if (qv == 255) n_ad_sat++;
    }
    // 상위 10개 tau_u oa_id를 진단용으로 출력
    std::vector<std::pair<float, uint64_t>> top_t;
    top_t.reserve(bb_list.size());
    for (uint32_t u : bb_list) if (deg[u] >= 5) top_t.push_back({final_tau[u], nodes[u].oa_id});
    std::sort(top_t.begin(), top_t.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::cout << "  [adelic] mode=phi3(tau_inf+1-C_u+LCA_h) (Louvain 0%, dom 0%, conf 0%, clip 0%) p50="
              << std::setprecision(1) << p50 << " p50_1mC=" << std::setprecision(3) << p50_c
              << " p50_h=" << std::setprecision(2) << p50_h
              << " p98=" << std::setprecision(1) << p98 << " max=" << t_max
              << " phi_max=" << std::setprecision(3) << phi_max
              << " >=20%=" << n_ad_high << " sat255=" << n_ad_sat << "\n  [top-tau]";
    for (size_t k = 0; k < std::min<size_t>(10, top_t.size()); ++k) {
      std::cout << " W" << top_t[k].second << "(" << int(std::round(top_t[k].first)) << ")";
    }
    std::cout << "\n";
    tau_u.swap(final_tau);
  } else {
    std::cout << "  [adelic] mode=" << (has_louvain ? "unsupervised-louvain" : "dom-fallback")
              << " >=20% count=" << n_ad_high << "\n";
  }
  if (is_adelic_I && has_louvain) {
    // Louvain 라벨을 전혀 보지 않은 물리 응력 tau_u 및 ||I_u^dev||_F가 실제 경계 장력(T_cross)을 얼마나 재현하는지 측정
    double mt = 0, ma = 0, ms = 0; size_t nc = 0;
    for (uint32_t u : bb_list) {
      if (comm[u] < 0 || deg[u] < 2) continue;
      mt += tau_u[u]; ma += (is_var ? louvain_tcross_q[u] : adelic_q[u]) / 255.0; ms += i_snorm[u]; nc++;
    }
    if (nc > 10) {
      mt /= nc; ma /= nc; ms /= nc;
      double ct = 0, vt = 0, va = 0, cs = 0, vs = 0;
      for (uint32_t u : bb_list) {
        if (comm[u] < 0 || deg[u] < 2) continue;
        double dt = tau_u[u] - mt, da = ((is_var ? louvain_tcross_q[u] : adelic_q[u]) / 255.0) - ma, ds = i_snorm[u] - ms;
        ct += dt * da; vt += dt * dt; va += da * da;
        cs += ds * da; vs += ds * ds;
      }
      std::cout << "  [self-stress] n=" << nc
                << " mean_tau=" << std::setprecision(1) << mt
                << " corr(tau_u, T_cross)=" << std::setprecision(4) << (ct / std::sqrt(vt * va + 1e-12))
                << " corr(|I_dev|, T_cross)=" << (cs / std::sqrt(vs * va + 1e-12)) << "\n";
    }
  }
  auto quant16 = [](float v) -> int16_t {
    return int16_t(std::clamp(std::round(v * 32.767f), -32767.0f, 32767.0f));
  };
  {
    std::ofstream out(data + "/coords_3d.bin", std::ios::binary);
    uint32_t magic = 0x43573344u;  // "CW3D"
    float scale_f = 1000.0f;
    out.write(reinterpret_cast<const char*>(&magic), 4);
    out.write(reinterpret_cast<const char*>(&N), 4);
    out.write(reinterpret_cast<const char*>(&scale_f), 4);
    for (uint32_t i = 0; i < N; ++i) {
      uint8_t cl = uint8_t(std::min(63.0, std::log10(nodes[i].cited + 1.0) * 10.0));
      int8_t cm = (comm[i] >= 0 && comm[i] < 20) ? int8_t(comm[i]) : int8_t(-1);
      Star3D s{quant16(x[i]), quant16(y[i]), quant16(z[i]), nodes[i].fld, nodes[i].dom, cl,
               uint8_t(deg[i] > 0 ? 1 : 0), cm, adelic_q[i]};
      out.write(reinterpret_cast<const char*>(&s), sizeof(s));
    }
  }

  // 5b) 실제 32^3 물리 질량·인용 밀도장 density_3d.bin ("CD3D", 32 KB, 정규화 [-1000,1000]^3 기준!)
  {
    constexpr int D = 32;
    constexpr int DSZ = D * D * D;
    std::vector<float> den(DSZ, 0.0f), tmp(DSZ, 0.0f);
    auto didx = [&](int ix, int iy, int iz) { return (iz * D + iy) * D + ix; };
    for (uint32_t i : active) {
      float fx = (x[i] + 1000.0f) * (float(D - 1) / 2000.0f);
      float fy = (y[i] + 1000.0f) * (float(D - 1) / 2000.0f);
      float fz = (z[i] + 1000.0f) * (float(D - 1) / 2000.0f);
      int ix = std::clamp(int(fx), 0, D - 2);
      int iy = std::clamp(int(fy), 0, D - 2);
      int iz = std::clamp(int(fz), 0, D - 2);
      float tx = fx - ix, ty = fy - iy, tz = fz - iz, m = mass[i];
      for (int dz = 0; dz <= 1; ++dz) {
        float wz = dz ? tz : (1.0f - tz);
        for (int dy = 0; dy <= 1; ++dy) {
          float wy = dy ? ty : (1.0f - ty);
          for (int dx = 0; dx <= 1; ++dx) {
            float wx = dx ? tx : (1.0f - tx);
            den[didx(ix + dx, iy + dy, iz + dz)] += m * wx * wy * wz;
          }
        }
      }
    }
    // 분리형 3-tap 가우시안 [0.25, 0.5, 0.25] 2회로 부드러운 연속 밀도 퍼텐셜 생성
    for (int pass = 0; pass < 2; ++pass) {
      for (int iz = 0; iz < D; ++iz)
        for (int iy = 0; iy < D; ++iy)
          for (int ix = 0; ix < D; ++ix) {
            float c = den[didx(ix, iy, iz)] * 0.5f;
            float l = den[didx(std::max(0, ix - 1), iy, iz)] * 0.25f;
            float r = den[didx(std::min(D - 1, ix + 1), iy, iz)] * 0.25f;
            tmp[didx(ix, iy, iz)] = l + c + r;
          }
      for (int iz = 0; iz < D; ++iz)
        for (int iy = 0; iy < D; ++iy)
          for (int ix = 0; ix < D; ++ix) {
            float c = tmp[didx(ix, iy, iz)] * 0.5f;
            float l = tmp[didx(ix, std::max(0, iy - 1), iz)] * 0.25f;
            float r = tmp[didx(ix, std::min(D - 1, iy + 1), iz)] * 0.25f;
            den[didx(ix, iy, iz)] = l + c + r;
          }
      for (int iz = 0; iz < D; ++iz)
        for (int iy = 0; iy < D; ++iy)
          for (int ix = 0; ix < D; ++ix) {
            float c = den[didx(ix, iy, iz)] * 0.5f;
            float l = den[didx(ix, iy, std::max(0, iz - 1))] * 0.25f;
            float r = den[didx(ix, iy, std::min(D - 1, iz + 1))] * 0.25f;
            tmp[didx(ix, iy, iz)] = l + c + r;
          }
      den.swap(tmp);
    }
    std::vector<float> nz; nz.reserve(DSZ);
    for (float v : den) if (v > 1e-5f) nz.push_back(v);
    std::sort(nz.begin(), nz.end());
    float p_hi = nz.empty() ? 1.0f : nz[size_t(nz.size() * 0.996)];
    float norm_log = 1.0f / std::log1p(12.0f);
    std::vector<uint8_t> d_u8(DSZ, 0);
    for (int k = 0; k < DSZ; ++k) {
      float t = std::log1p(std::max(0.0f, den[k]) * 12.0f / std::max(1e-5f, p_hi)) * norm_log;
      d_u8[k] = uint8_t(std::clamp(std::round(t * 255.0f), 0.0f, 255.0f));
    }
    std::ofstream df(data + "/density_3d.bin", std::ios::binary);
    uint32_t magic = 0x43443344u;  // "CD3D"
    uint32_t dim = D;
    df.write(reinterpret_cast<const char*>(&magic), 4);
    df.write(reinterpret_cast<const char*>(&dim), 4);
    df.write(reinterpret_cast<const char*>(d_u8.data()), DSZ);
  }

  // 6) edges_3d.bin ("CE32"): c_e 팔레트(<=65534) + 3D 아델 봉합선 + LOD/군집 정렬!
  uint32_t n_e3d = 0, n_ctrl = 0, n_core = 0, n_adelic_b = 0;
  {
    n_ctrl = uint32_t(std::min<size_t>(events.size(), 65534));
    std::vector<std::array<int16_t, 3>> ctrl_pts(n_ctrl, {0, 0, 0});
    // 노드별 소속 하이퍼에지 CSR (정렬된 event id 목록 -> 2-포인터 교집합 고속 탐색!)
    std::vector<std::vector<uint16_t>> node_evs(N);
    std::vector<uint16_t> ev_sz(n_ctrl, 0);
    for (uint32_t ei = 0; ei < n_ctrl; ++ei) {
      const auto& ev = events[ei];
      double sx = 0, sy = 0, sz = 0; int cnt = 0;
      for (uint32_t u : ev) {
        sx += x[u]; sy += y[u]; sz += z[u]; cnt++;
        node_evs[u].push_back(uint16_t(ei));
      }
      if (cnt > 0) {
        ctrl_pts[ei] = {quant16(float(sx / cnt)), quant16(float(sy / cnt)),
                        quant16(float(sz / cnt))};
      }
      ev_sz[ei] = uint16_t(std::min<size_t>(ev.size(), 65535));
    }
    for (uint32_t u = 0; u < N; ++u) {
      auto& vec = node_evs[u];
      if (vec.size() > 1) std::sort(vec.begin(), vec.end());
    }
    // 유효저항 정규화 (log1p p99.5)
    float er_max = 1e-4f;
    {
      std::vector<float> evs; evs.reserve(active.size());
      for (uint32_t u : active) if (er[u] > 0) evs.push_back(er[u]);
      if (!evs.empty()) {
        std::sort(evs.begin(), evs.end());
        er_max = std::max(1e-4f, evs[size_t(evs.size() * 0.99)]);
      }
    }
    auto find_best_ctrl = [&](uint32_t u, uint32_t v) -> uint16_t {
      const auto& a = node_evs[u];
      const auto& b = node_evs[v];
      if (a.empty() || b.empty()) return 0xFFFFu;
      size_t i = 0, j = 0;
      uint16_t best = 0xFFFFu, best_sz = 65535u;
      while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
          uint16_t s = ev_sz[a[i]];
          if (s < best_sz) { best_sz = s; best = a[i]; }
          ++i; ++j;
        } else if (a[i] < b[j]) ++i;
        else ++j;
      }
      return best;
    };

    // unified_var: Louvain·dom 0% 자기일관 아델릭 장력 (τ_u + τ_v) × ‖x_u - x_v‖ 상위 480개 봉합선!
    struct CandB { uint32_t u, v; float score; };
    std::vector<CandB> bcands;
    for (uint32_t u = 0; u < N; ++u) {
      if (is_var) {
        if (tau_u[u] <= 0.0f) continue;
      } else if (has_louvain ? (comm[u] < 0) : (nodes[u].dom == 0)) {
        continue;
      }
      for (uint64_t p = off[u]; p < off[u + 1]; ++p) {
        uint32_t v = adj[p];
        if (v <= u) continue;
        if (is_var) {
          if (tau_u[v] <= 0.0f) continue;
        } else if (has_louvain ? (comm[v] < 0 || comm[u] == comm[v])
                               : (nodes[v].dom == 0 || nodes[u].dom == nodes[v].dom)) {
          continue;
        }
        // 1M 초대형 그래프에서는 교차 후보를 균일 샘플링해 정렬 시간 수십 초 단축
        if (ah.n_undir > 1000000ULL && ((u ^ v) & 7u) != 0u) continue;
        float dx = x[u] - x[v], dy = y[u] - y[v], dz = z[u] - z[v];
        float d = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (is_var) {
          bcands.push_back({u, v, (tau_u[u] + tau_u[v]) * d});
        } else {
          float cmin = float(std::min(nodes[u].cited, nodes[v].cited));
          bcands.push_back({u, v, d / std::log1p(cmin + 1.0f)});
        }
      }
    }
    // is_var(unified_var)에서는 (τ_u + τ_v) × ‖x_u - x_v‖ 가 큰 '상위' 고장력 봉합선 480개를 선택한다.
    // 기존 else 분기(d / log1p(cmin + 1))는 값이 작을수록 좋은 최단 고인용 다리이므로 오름차순을 유지한다.
    std::sort(bcands.begin(), bcands.end(), [&](const CandB& a, const CandB& b) {
      return is_var ? (a.score > b.score) : (a.score < b.score);
    });
    std::unordered_map<uint64_t, uint8_t> bridge_set;
    std::vector<uint8_t> used_b(N, 0);
    for (const auto& c : bcands) {
      if (n_adelic_b >= 480) break;
      if (used_b[c.u] >= 2 || used_b[c.v] >= 2) continue;
      used_b[c.u]++; used_b[c.v]++;
      bridge_set[(uint64_t(c.u) << 32) | c.v] = 1;
      n_adelic_b++;
    }

    uint64_t stride = (ah.n_undir > 150000ULL) ? (ah.n_undir / 140000ULL) : 1ULL;
    uint64_t seen = 0;
    std::vector<Edge3DRec> es;
    es.reserve(170000);
    for (uint32_t u = 0; u < N; ++u) {
      for (uint64_t p = off[u]; p < off[u + 1]; ++p) {
        uint32_t v = adj[p];
        if (v <= u) continue;
        bool is_ab = bridge_set.count((uint64_t(u) << 32) | v) > 0;
        bool keep_special = is_ab || (N <= 300000 && ((comm[u] == 11 && comm[v] == 8) || (comm[u] == 8 && comm[v] == 11)));
        if (keep_special || (seen % stride) == 0) {
          uint16_t ci = find_best_ctrl(u, v);
          uint8_t fl = (is_ab ? 1u : 0u) | (ci != 0xFFFFu ? 2u : 0u);
          float esum = (er[u] + er[v]) * 0.5f;
          float eq = std::log1p(std::max(0.0f, esum) * 6.0f / er_max) / std::log1p(6.0f);
          es.push_back({u, v, ci, fl, uint8_t(std::clamp(std::round(eq * 255.0f), 0.0f, 255.0f))});
        }
        seen++;
      }
    }

    // LOD 버킷 정렬: 긴 다리(화면에서 실제로 곡률이 보이는 필라멘트!) + 아델 봉합선 + 교차 군집 우선!
    // 기존 has_ctrl(+500) 가중은 p50=15.8(7px) 단거리 선만 채워 곡선이 안 보였음.
    auto core_score = [&](const Edge3DRec& r) -> float {
      if (r.flags & 1u) return 1e6f;
      float dx = x[r.v] - x[r.u], dy = y[r.v] - y[r.u], dz = z[r.v] - z[r.u];
      float len = std::sqrt(dx * dx + dy * dy + dz * dz);
      // unified_var에서는 Louvain 경계 가점(+120) 대신 양 끝점 자기일관 아델릭 장력(τ_u 평균)을 사용해
      // edges_3d.bin 핵심 LOD 선정까지 외부 라벨(Louvain/dom) 0%로 통일한다.
      float cross = is_var
                        ? ((float(adelic_q[r.u]) + float(adelic_q[r.v])) * (0.5f / 255.0f)) * 120.0f
                        : ((comm[r.u] != comm[r.v]) ? 120.0f : 0.0f);
      float has_c = (r.flags & 2u && len >= 60.0f) ? 80.0f : 0.0f;
      return len * (1.0f + float(r.er_q) / 255.0f * 0.6f) + cross + has_c;
    };
    std::vector<std::pair<float, Edge3DRec>> scored;
    scored.reserve(es.size());
    for (const auto& r : es) scored.push_back({core_score(r), r});
    std::stable_sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
      return a.first > b.first;
    });
    n_e3d = uint32_t(scored.size());
    n_core = uint32_t(std::min<size_t>(40000, scored.size()));
    es.clear();
    for (const auto& pr : scored) es.push_back(pr.second);
    // 버킷 내부 정렬: unified_var에서는 Louvain(comm) 대신 결정론적 정점 인덱스 순으로 묶어
    // GPU 정점 캐시 지역성을 유지하면서 외부 군집/분류 라벨 의존성을 완전히 제거한다.
    auto by_bucket = [&](const Edge3DRec& a, const Edge3DRec& b) {
      if (is_var) return (a.u != b.u) ? (a.u < b.u) : (a.v < b.v);
      return comm[a.u] < comm[b.u];
    };
    std::sort(es.begin(), es.begin() + n_core, by_bucket);
    std::sort(es.begin() + n_core, es.end(), by_bucket);

    std::ofstream ef(data + "/edges_3d.bin", std::ios::binary);
    uint32_t magic = 0x43453332u;  // "CE32" (v2 instanced + c_e palette + LOD)
    ef.write(reinterpret_cast<const char*>(&magic), 4);
    ef.write(reinterpret_cast<const char*>(&n_ctrl), 4);
    ef.write(reinterpret_cast<const char*>(&n_e3d), 4);
    ef.write(reinterpret_cast<const char*>(&n_core), 4);
    ef.write(reinterpret_cast<const char*>(&n_adelic_b), 4);
    if (n_ctrl > 0) {
      ef.write(reinterpret_cast<const char*>(ctrl_pts.data()), size_t(n_ctrl) * 6);
    }
    if (n_e3d > 0) {
      ef.write(reinterpret_cast<const char*>(es.data()), size_t(n_e3d) * sizeof(Edge3DRec));
    }
  }

  // 7) 3D 검증 지표: 분야 분리도(d4/fld, d4/sf), C11 <-> C8 거리, 3D 보이드 비율(32^3)
  auto median3 = [&](const std::vector<uint32_t>& ids) -> std::array<float, 3> {
    if (ids.empty()) return {0, 0, 0};
    std::vector<float> ax, ay, az;
    ax.reserve(ids.size()); ay.reserve(ids.size()); az.reserve(ids.size());
    for (uint32_t u : ids) { ax.push_back(x[u]); ay.push_back(y[u]); az.push_back(z[u]); }
    std::nth_element(ax.begin(), ax.begin() + ax.size() / 2, ax.end());
    std::nth_element(ay.begin(), ay.begin() + ay.size() / 2, ay.end());
    std::nth_element(az.begin(), az.begin() + az.size() / 2, az.end());
    return {ax[ax.size() / 2], ay[ay.size() / 2], az[az.size() / 2]};
  };
  std::vector<std::vector<uint32_t>> by_fld(38), by_comm(20);
  for (uint32_t i : active) {
    if (nodes[i].fld < 38) by_fld[nodes[i].fld].push_back(i);
    if (comm[i] >= 0 && comm[i] < 20) by_comm[comm[i]].push_back(i);
  }
  auto c_dist = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
    return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                     (a[2] - b[2]) * (a[2] - b[2]));
  };

  // 진단용 거리비 샘플링도 결정론적 SplitMix64 해시로 교체 (<random> 의존 0%)
  auto det_pick = [&](uint64_t s) -> size_t {
    uint64_t z = s * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    return size_t((z ^ (z >> 27)) % active.size());
  };
  double sf_s = 0, sf_c = 0, fl_s = 0, fl_c = 0, dd_s = 0, dd_c = 0;
  for (int k = 0; k < 300000; ++k) {
    uint32_t a = active[det_pick(uint64_t(k) * 2 + 1)], b = active[det_pick(uint64_t(k) * 2 + 2)];
    if (a == b) continue;
    double d = std::sqrt((x[a] - x[b]) * (x[a] - x[b]) + (y[a] - y[b]) * (y[a] - y[b]) +
                         (z[a] - z[b]) * (z[a] - z[b]));
    if (nodes[a].sf == nodes[b].sf) { sf_s += d; sf_c++; }
    if (nodes[a].fld == nodes[b].fld) { fl_s += d; fl_c++; }
    if (nodes[a].dom != nodes[b].dom) { dd_s += d; dd_c++; }
  }
  double mean_dd = dd_c > 0 ? dd_s / dd_c : 1.0;

  // 32^3 구 내부 보이드 비율
  std::vector<uint8_t> occ(32 * 32 * 32, 0);
  float r90 = rads[size_t(rads.size() * 0.90)] * sc;
  for (uint32_t i : active) {
    int ix = int((x[i] / r90 + 1.0f) * 16.0f);
    int iy = int((y[i] / r90 + 1.0f) * 16.0f);
    int iz = int((z[i] / r90 + 1.0f) * 16.0f);
    if (ix >= 0 && ix < 32 && iy >= 0 && iy < 32 && iz >= 0 && iz < 32)
      occ[(iz * 32 + iy) * 32 + ix] = 1;
  }
  uint32_t sp_tot = 0, sp_empty = 0;
  for (int zz = 0; zz < 32; ++zz)
    for (int yy = 0; yy < 32; ++yy)
      for (int xx = 0; xx < 32; ++xx) {
        float rx = (xx + 0.5f - 16) / 16, ry = (yy + 0.5f - 16) / 16, rz = (zz + 0.5f - 16) / 16;
        if (rx * rx + ry * ry + rz * rz > 1.0f) continue;
        sp_tot++; if (!occ[(zz * 32 + yy) * 32 + xx]) sp_empty++;
      }

  // meta_3d.json 저장 (이봉 분포 분야는 1·2위 실제 밀도 피크를 field_peaks로 자동 2분할 기록)
  {
    auto find_field_peaks = [&](const std::vector<uint32_t>& ids) {
      std::vector<std::array<float, 3>> out;
      if (ids.empty()) return out;
      constexpr float CELL = 100.0f, R_ASSIGN = 260.0f, MIN_SEP = 380.0f, MIN_RATIO = 0.30f;
      constexpr int GN = 20, GS = GN * GN * GN;
      std::vector<int> vox(GS, 0);
      auto vidx = [](int vx, int vy, int vz) { return (vz * GN + vy) * GN + vx; };
      auto dist3 = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
        return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                         (a[2] - b[2]) * (a[2] - b[2]));
      };
      // 1) 분야 소속 논문 좌표를 100 단위 3D 복셀 격자(20^3)에 누적한다.
      for (uint32_t u : ids) {
        int vx = std::clamp(int((x[u] + 1000.0f) / CELL), 0, GN - 1);
        int vy = std::clamp(int((y[u] + 1000.0f) / CELL), 0, GN - 1);
        int vz = std::clamp(int((z[u] + 1000.0f) / CELL), 0, GN - 1);
        vox[vidx(vx, vy, vz)]++;
      }
      // 2) 3x3x3 박스 평활화로 국소 밀도 순위를 매겨 최빈값 후보를 찾는다.
      std::vector<std::pair<int, int>> ranked;
      for (int vz = 0; vz < GN; ++vz) {
        for (int vy = 0; vy < GN; ++vy) {
          for (int vx = 0; vx < GN; ++vx) {
            if (!vox[vidx(vx, vy, vz)]) continue;
            int s = 0;
            for (int dz = -1; dz <= 1; ++dz) {
              int zz = vz + dz;
              if (zz < 0 || zz >= GN) continue;
              for (int dy = -1; dy <= 1; ++dy) {
                int yy = vy + dy;
                if (yy < 0 || yy >= GN) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                  int xx = vx + dx;
                  if (xx < 0 || xx >= GN) continue;
                  s += vox[vidx(xx, yy, zz)];
                }
              }
            }
            ranked.push_back({s, vidx(vx, vy, vz)});
          }
        }
      }
      if (ranked.empty()) return out;
      std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
      });
      auto vpos = [&](int id) -> std::array<float, 3> {
        int vx = id % GN, vy = (id / GN) % GN, vz = id / (GN * GN);
        return {vx * CELL - 950.0f, vy * CELL - 950.0f, vz * CELL - 950.0f};
      };
      // 3) 반경 R_ASSIGN 안의 논문 평균으로 피크 좌표를 정밀화한다.
      auto refine = [&](const std::array<float, 3>& c) -> std::array<float, 3> {
        double sx = 0, sy = 0, sz = 0;
        int cnt = 0;
        for (uint32_t u : ids) {
          std::array<float, 3> p{x[u], y[u], z[u]};
          if (dist3(p, c) <= R_ASSIGN) { sx += p[0]; sy += p[1]; sz += p[2]; cnt++; }
        }
        if (!cnt) return c;
        return {float(sx / cnt), float(sy / cnt), float(sz / cnt)};
      };
      auto p1 = refine(vpos(ranked[0].second));
      bool split = false;
      std::array<float, 3> p2 = p1;
      // 4) 1위 피크와 MIN_SEP 이상 떨어진 2위 피크를 상호 배타 보로노이 배정으로 검증한다.
      for (size_t i = 1; i < ranked.size(); ++i) {
        auto vp = vpos(ranked[i].second);
        if (dist3(vp, p1) < MIN_SEP) continue;
        auto c2_raw = refine(vp);
        if (dist3(c2_raw, p1) < MIN_SEP) continue;
        double sx1 = 0, sy1 = 0, sz1 = 0, sx2 = 0, sy2 = 0, sz2 = 0;
        int n1 = 0, n2 = 0;
        for (uint32_t u : ids) {
          std::array<float, 3> p{x[u], y[u], z[u]};
          float d1 = dist3(p, p1), d2 = dist3(p, c2_raw);
          if (d1 <= R_ASSIGN && d1 <= d2) { sx1 += p[0]; sy1 += p[1]; sz1 += p[2]; n1++; }
          else if (d2 <= R_ASSIGN && d2 < d1) { sx2 += p[0]; sy2 += p[1]; sz2 += p[2]; n2++; }
        }
        if (n1 > 0 && n2 > 0 && float(n2) >= float(n1) * MIN_RATIO) {
          std::array<float, 3> c1{float(sx1 / n1), float(sy1 / n1), float(sz1 / n1)};
          std::array<float, 3> c2{float(sx2 / n2), float(sy2 / n2), float(sz2 / n2)};
          if (dist3(c1, c2) >= MIN_SEP) { p1 = c1; p2 = c2; split = true; }
        }
        break;
      }
      out.push_back(p1);
      if (split) out.push_back(p2);
      return out;
    };

    std::vector<std::vector<std::array<float, 3>>> f_peaks(37);
    for (int f = 11; f <= 36; ++f) f_peaks[f] = find_field_peaks(by_fld[f]);

    std::ofstream jf(data + "/meta_3d.json");
    jf << std::fixed << std::setprecision(1);
    jf << "{\n  \"n_nodes\": " << N << ",\n  \"n_edges_3d\": " << n_e3d
       << ",\n  \"fields\": {";
    bool first = true;
    for (int f = 11; f <= 36; ++f) {
      if (f_peaks[f].empty()) continue;
      auto m = f_peaks[f][0];
      if (!first) jf << ", ";
      first = false;
      jf << "\"" << f << "\": [" << m[0] << ", " << m[1] << ", " << m[2] << "]";
    }
    jf << "},\n  \"field_peaks\": {";
    first = true;
    for (int f = 11; f <= 36; ++f) {
      if (f_peaks[f].empty()) continue;
      if (!first) jf << ", ";
      first = false;
      jf << "\"" << f << "\": [";
      for (size_t k = 0; k < f_peaks[f].size(); ++k) {
        if (k) jf << ", ";
        auto m = f_peaks[f][k];
        jf << "[" << m[0] << ", " << m[1] << ", " << m[2] << "]";
      }
      jf << "]";
    }
    jf << "},\n  \"comms\": {";
    first = true;
    for (int c = 0; c < 20; ++c) {
      if (by_comm[c].empty()) continue;
      auto m = median3(by_comm[c]);
      if (!first) jf << ", ";
      first = false;
      jf << "\"" << c << "\": [" << m[0] << ", " << m[1] << ", " << m[2] << "]";
    }
    jf << "}\n}\n";
  }

  auto c11 = median3(by_comm[11]), c8 = median3(by_comm[8]), c1 = median3(by_comm[1]);
  auto c2 = median3(by_comm[2]), c6 = median3(by_comm[6]);
  float nr10 = rads[size_t(rads.size() * 0.10)] * sc;
  float nr50 = rads[size_t(rads.size() * 0.50)] * sc;
  float nr90 = rads[size_t(rads.size() * 0.90)] * sc;
  double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
  std::cout << std::fixed << std::setprecision(2)
            << "\n=== 3D PPPM + Support(u) DONE in " << total_sec << "s ===\n"
            << "  coords_3d.bin (" << (12 + size_t(N) * 12) / 1024 << " KB) | density_3d.bin (32 KB)"
            << " | edges_3d.bin (" << (20 + size_t(n_ctrl) * 6 + size_t(n_e3d) * 12) / 1024
            << " KB, " << n_e3d << " edges, ctrl=" << n_ctrl << ", core=" << n_core
            << ", adelic_b=" << n_adelic_b << ")\n"
            << "  r10=" << std::setprecision(1) << nr10 << " r50=" << nr50 << " r90=" << nr90
            << " r10/r50=" << std::setprecision(3) << (nr10 / std::max(1.0f, nr50)) << "\n"
            << "  3D void(32^3 sphere)=" << std::setprecision(2)
            << (100.0 * sp_empty / std::max(1u, sp_tot)) << "%\n"
            << "  d4/sf=" << (mean_dd / std::max(1e-6, sf_c > 0 ? sf_s / sf_c : 1.0))
            << "x | d4/fld=" << (mean_dd / std::max(1e-6, fl_c > 0 ? fl_s / fl_c : 1.0)) << "x\n"
            << "  dist(C11 천체, C8 원자)=" << std::setprecision(0) << c_dist(c11, c8)
            << " | dist(C11 천체, C2 AI)=" << c_dist(c11, c2)
            << " | dist(C11 천체, C1 경영)=" << c_dist(c11, c1)
            << " | C6 기후 r=" << c_dist(c6, {0, 0, 0}) << "\n";
  return 0;
}
