/**
 * build_octree_3d.cpp
 *
 * OpenAlex 3억~4.8억 편 규모에서도 브라우저 RAM/VRAM을 일정 상한(< 400 MB)으로 고정하기 위한
 * MERA-LOD 3D 옥트리 타일 패커 (단일 바이너리 octree_tiles.bin + manifest.json, HTTP 206 Range 호환!)
 *
 * 핵심 설계:
 *   1) 중복 0% 가산(Additive) 옥트리: 전체 별 합계 == 원본 coords_3d.bin 정확히 일치
 *   2) 단일 무상수 물리 불변량 Φ(u) = τ_u · log10(1 + c_u) 승격(Promotion):
 *        임의 가중치(0.55/0.45/0.50) 없이 장력 × 인용 로그 상위 별을 상위 타일로 승격
 *   3) 자기완결 엣지(22 B, 2B 정렬): c_e 동시인용 제어점 상대 벡터(int8 × 3)까지 내장해
 *      타일이 LRU 퇴출되어도 기본 뷰어와 동일한 c_e + ∇ρ 곡선을 렌더링
 *   4) 실제 별 분포 기반 16³ RGB8 평균 색장(color_fld_16.bin / color_comm_16.bin, 각 12 KB) 생성
 *   5) 단일 팩 파일: 수백만 소형 파일 없이 S3/HTTP Range(206) 직결 스트리밍!
 *
 * 컴파일:
 *   clang++ -O3 -std=c++17 -Wall -Wextra build_octree_3d.cpp -o build_octree_3d
 */

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#pragma pack(push, 1)
struct Star3D {
  int16_t qx, qy, qz;
  uint8_t fld, dom, cited_log, is_conn;
  int8_t comm;
  uint8_t adelic_q;
};
struct CtrlPt {
  int16_t qx, qy, qz;
};
struct Edge3DRec {
  uint32_t u, v;
  uint16_t ctrl_idx;
  uint8_t flags, er_q;
};
// 자기완결 스트리밍 엣지 (22 B, WebGL2 gl.SHORT 2바이트 정렬 보장):
//   p0/p1 int16(12B) + f0,f1(2B) + c0,c1(2B) + flags,er_q(2B) + c_e 상대 오프셋 int8×3(3B) + pad(1B)
struct SelfEdge {
  int16_t x0, y0, z0;
  int16_t x1, y1, z1;
  uint8_t f0, f1;
  int8_t c0, c1;
  uint8_t flags, er_q;
  int8_t cx, cy, cz;
  uint8_t pad;
};
#pragma pack(pop)
static_assert(sizeof(SelfEdge) == 22, "SelfEdge must be 22 bytes for gl.SHORT alignment");

// HTTP 206 Range 단일 전송 청크 상수(256 KB) 하나로 별·엣지 용량을 파생 유도
static constexpr uint32_t TARGET_CHUNK_BYTES = 256u * 1024u;
static constexpr uint32_t STAR_PACK_B = sizeof(Star3D) + sizeof(uint32_t);  // 16 B (Star3D 12 + orig_idx 4)
static constexpr uint32_t TILE_CAP = (TARGET_CHUNK_BYTES / 2u) / STAR_PACK_B;      // 8,192편 (~128 KB)
static constexpr uint32_t EDGE_ROOT_CAP = (TARGET_CHUNK_BYTES / 2u) / sizeof(SelfEdge);  // 5,957선 (~128 KB)
static constexpr float MIN_CELL_HALF = 1.0f;  // int16 좌표 해상도 한계 기반 자연 종료 (임의 MAX_DEPTH 제거)

struct Tile {
  std::string key;
  int parent = -1;
  int depth = 0;
  float cx = 0, cy = 0, cz = 0, half = 1000.0f;
  int children[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  std::vector<uint32_t> star_ids;
  std::vector<SelfEdge> edges;
  uint64_t star_off = 0;
  uint64_t edge_off = 0;
  uint64_t idx_off = 0;
  float avg_tau = 0.0f;
  uint32_t bridge_cnt = 0;
};

static std::vector<Tile> g_tiles;
static std::vector<Star3D> g_stars;
static std::vector<float> g_salience;
static std::vector<uint8_t> g_is_bridge_end;
static std::vector<int> g_star_tile;  // 각 별이 최종 배치된 타일 ID (엣지 LCA 배정용!)

static int build_node(const std::string& key, int parent, int depth,
                      float cx, float cy, float cz, float half,
                      std::vector<uint32_t>&& ids) {
  int tid = int(g_tiles.size());
  g_tiles.emplace_back();
  g_tiles[tid].key = key;
  g_tiles[tid].parent = parent;
  g_tiles[tid].depth = depth;
  g_tiles[tid].cx = cx;
  g_tiles[tid].cy = cy;
  g_tiles[tid].cz = cz;
  g_tiles[tid].half = half;

  if (ids.size() <= TILE_CAP || half <= MIN_CELL_HALF) {
    g_tiles[tid].star_ids = std::move(ids);
    for (uint32_t u : g_tiles[tid].star_ids) g_star_tile[u] = tid;
    return tid;
  }

  // MERA τ_u 승격: 중요도(자기일관 장력 τ_u + 인용 로그 + 봉합선 끝점 가산) 상위 TILE_CAP개만 이 타일에 승격!
  std::nth_element(ids.begin(), ids.begin() + TILE_CAP, ids.end(),
                   [&](uint32_t a, uint32_t b) { return g_salience[a] > g_salience[b]; });
  g_tiles[tid].star_ids.assign(ids.begin(), ids.begin() + TILE_CAP);
  for (uint32_t u : g_tiles[tid].star_ids) g_star_tile[u] = tid;

  std::array<std::vector<uint32_t>, 8> buckets;
  const float invq = 1.0f / 32.767f;
  for (size_t i = TILE_CAP; i < ids.size(); ++i) {
    uint32_t u = ids[i];
    float x = g_stars[u].qx * invq;
    float y = g_stars[u].qy * invq;
    float z = g_stars[u].qz * invq;
    int oct = (x >= cx ? 1 : 0) | (y >= cy ? 2 : 0) | (z >= cz ? 4 : 0);
    buckets[oct].push_back(u);
  }
  ids.clear();
  ids.shrink_to_fit();

  float ch = half * 0.5f;
  for (int oct = 0; oct < 8; ++oct) {
    if (buckets[oct].empty()) continue;
    float ncx = cx + ((oct & 1) ? ch : -ch);
    float ncy = cy + ((oct & 2) ? ch : -ch);
    float ncz = cz + ((oct & 4) ? ch : -ch);
    int cid = build_node(key + char('0' + oct), tid, depth + 1, ncx, ncy, ncz, ch,
                         std::move(buckets[oct]));
    g_tiles[tid].children[oct] = cid;
  }
  return tid;
}

static int tile_lca(int a, int b) {
  if (a < 0) return std::max(0, b);
  if (b < 0) return a;
  while (g_tiles[a].depth > g_tiles[b].depth) a = g_tiles[a].parent;
  while (g_tiles[b].depth > g_tiles[a].depth) b = g_tiles[b].parent;
  while (a != b) { a = g_tiles[a].parent; b = g_tiles[b].parent; }
  return a;
}

static int hex_val(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static bool parse_hex_rgb(const std::string& h, float out[3]) {
  if (h.size() != 7 || h[0] != '#') return false;
  int r0 = hex_val(h[1]), r1 = hex_val(h[2]);
  int g0 = hex_val(h[3]), g1 = hex_val(h[4]);
  int b0 = hex_val(h[5]), b1 = hex_val(h[6]);
  if (r0 < 0 || r1 < 0 || g0 < 0 || g1 < 0 || b0 < 0 || b1 < 0) return false;
  out[0] = float((r0 << 4) | r1) / 255.0f;
  out[1] = float((g0 << 4) | g1) / 255.0f;
  out[2] = float((b0 << 4) | b1) / 255.0f;
  return true;
}

// meta_app.json의 taxonomy.fields 블록에서 26개 분야 색상을 의존성 없이 직접 추출
static int load_field_palette(const std::string& meta_path, std::array<std::array<float, 3>, 40>& lut) {
  for (auto& c : lut) c = {0.58f, 0.64f, 0.72f};
  std::ifstream mf(meta_path);
  if (!mf) return 0;
  std::stringstream ss;
  ss << mf.rdbuf();
  const std::string txt = ss.str();
  size_t tax = txt.find("\"taxonomy\"");
  if (tax == std::string::npos) return 0;
  size_t fpos = txt.find("\"fields\"", tax);
  if (fpos == std::string::npos) return 0;
  size_t cur = txt.find('{', fpos);
  if (cur == std::string::npos) return 0;
  size_t end_sub = txt.find("\"subfields\"", cur);
  if (end_sub == std::string::npos) end_sub = txt.size();

  int found = 0;
  while (cur < end_sub) {
    size_t q0 = txt.find('"', cur);
    if (q0 == std::string::npos || q0 >= end_sub) break;
    size_t q1 = txt.find('"', q0 + 1);
    if (q1 == std::string::npos || q1 >= end_sub) break;
    std::string key = txt.substr(q0 + 1, q1 - q0 - 1);
    bool is_num = !key.empty();
    for (char ch : key) {
      if (!std::isdigit(static_cast<unsigned char>(ch))) { is_num = false; break; }
    }
    if (is_num && txt.find('{', q1) < txt.find(',', q1)) {
      int fid = std::stoi(key);
      size_t obj_end = txt.find('}', q1);
      size_t cpos = txt.find("\"color\"", q1);
      if (fid >= 0 && fid < 40 && cpos != std::string::npos && cpos < obj_end) {
        size_t hpos = txt.find('#', cpos);
        if (hpos != std::string::npos && hpos + 7 <= obj_end) {
          float rgb[3];
          if (parse_hex_rgb(txt.substr(hpos, 7), rgb)) {
            lut[fid] = {rgb[0], rgb[1], rgb[2]};
            found++;
          }
        }
      }
      cur = (obj_end == std::string::npos) ? end_sub : obj_end + 1;
    } else {
      cur = q1 + 1;
    }
  }
  return found;
}

// 실제 100만 별 좌표를 16³ RGB8 색장에 직접 가중 스플랫 후 4회 확산 블러로 공극 경계 매끄럽게 연결
static void bake_star_color_vol(const std::string& out_path, bool is_comm,
                                const std::array<std::array<float, 3>, 40>& fld_lut,
                                const std::array<std::array<float, 3>, 21>& comm_lut) {
  constexpr int S = 16;
  constexpr int SZ = S * S * S;
  std::vector<float> acc(SZ * 4, 0.0f), tmp(SZ * 4, 0.0f);
  const float inv_s = 1.0f / 65536.0f;
  for (const auto& s : g_stars) {
    if (!s.is_conn) continue;
    float nx = (float(s.qx) + 32768.0f) * inv_s;
    float ny = (float(s.qy) + 32768.0f) * inv_s;
    float nz = (float(s.qz) + 32768.0f) * inv_s;
    int ix = std::clamp(int(nx * S), 0, S - 1);
    int iy = std::clamp(int(ny * S), 0, S - 1);
    int iz = std::clamp(int(nz * S), 0, S - 1);
    int vidx = ((iz * S + iy) * S + ix) * 4;
    float w = 1.0f + float(s.cited_log) * 0.1f;
    const auto& c = is_comm ? comm_lut[(s.comm >= 0 && s.comm < 20) ? s.comm : 20]
                            : fld_lut[std::clamp<int>(s.fld, 0, 39)];
    acc[vidx] += c[0] * w;
    acc[vidx + 1] += c[1] * w;
    acc[vidx + 2] += c[2] * w;
    acc[vidx + 3] += w;
  }

  // 공극 복셀이 검은색으로 끊기지 않도록 3×3×3 확산 블러 4회 적용 (주변 필라멘트 실제 색 계승)
  for (int pass = 0; pass < 4; ++pass) {
    for (int z = 0; z < S; ++z) {
      for (int y = 0; y < S; ++y) {
        for (int x = 0; x < S; ++x) {
          float r = 0, g = 0, b = 0, w = 0;
          for (int dz = -1; dz <= 1; ++dz) {
            int zz = z + dz;
            if (zz < 0 || zz >= S) continue;
            for (int dy = -1; dy <= 1; ++dy) {
              int yy = y + dy;
              if (yy < 0 || yy >= S) continue;
              for (int dx = -1; dx <= 1; ++dx) {
                int xx = x + dx;
                if (xx < 0 || xx >= S) continue;
                float k = (dx == 0 && dy == 0 && dz == 0) ? 2.0f : 1.0f;
                int p = ((zz * S + yy) * S + xx) * 4;
                r += acc[p] * k;
                g += acc[p + 1] * k;
                b += acc[p + 2] * k;
                w += acc[p + 3] * k;
              }
            }
          }
          int dst = ((z * S + y) * S + x) * 4;
          tmp[dst] = r;
          tmp[dst + 1] = g;
          tmp[dst + 2] = b;
          tmp[dst + 3] = w;
        }
      }
    }
    acc.swap(tmp);
  }

  std::vector<uint8_t> rgb(SZ * 3, 0);
  for (int i = 0; i < SZ; ++i) {
    float w = acc[i * 4 + 3];
    if (w > 1e-6f) {
      rgb[i * 3] = uint8_t(std::clamp(int(std::lround(acc[i * 4] / w * 255.0f)), 0, 255));
      rgb[i * 3 + 1] = uint8_t(std::clamp(int(std::lround(acc[i * 4 + 1] / w * 255.0f)), 0, 255));
      rgb[i * 3 + 2] = uint8_t(std::clamp(int(std::lround(acc[i * 4 + 2] / w * 255.0f)), 0, 255));
    }
  }
  std::ofstream out(out_path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(rgb.data()), rgb.size());
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <data_dir>\n";
    return 2;
  }
  const std::string data_dir = argv[1];
  std::string out_dir = data_dir + "/octree";
  mkdir(out_dir.c_str(), 0755);

  auto t0 = std::chrono::steady_clock::now();

  // 1) coords_3d.bin 로드
  std::ifstream cf(data_dir + "/coords_3d.bin", std::ios::binary);
  uint32_t magic = 0, N = 0;
  float scale = 1000.0f;
  if (!cf || !cf.read(reinterpret_cast<char*>(&magic), 4) ||
      !cf.read(reinterpret_cast<char*>(&N), 4) ||
      !cf.read(reinterpret_cast<char*>(&scale), 4) || magic != 0x43573344u) {
    std::cerr << "Failed to read coords_3d.bin\n";
    return 1;
  }
  g_stars.resize(N);
  cf.read(reinterpret_cast<char*>(g_stars.data()), size_t(N) * sizeof(Star3D));

  // 2) edges_3d.bin 로드 (봉합선 끝점 + c_e 동시인용 제어점 팔레트 포함)
  std::vector<CtrlPt> ctrl_pts;
  std::vector<Edge3DRec> edges;
  uint32_t n_ctrl = 0, n_e3d = 0, n_core = 0, n_ab = 0;
  {
    std::ifstream ef(data_dir + "/edges_3d.bin", std::ios::binary);
    uint32_t em = 0;
    if (ef && ef.read(reinterpret_cast<char*>(&em), 4) && em == 0x43453332u) {
      ef.read(reinterpret_cast<char*>(&n_ctrl), 4);
      ef.read(reinterpret_cast<char*>(&n_e3d), 4);
      ef.read(reinterpret_cast<char*>(&n_core), 4);
      ef.read(reinterpret_cast<char*>(&n_ab), 4);
      ctrl_pts.resize(n_ctrl);
      if (n_ctrl > 0) {
        ef.read(reinterpret_cast<char*>(ctrl_pts.data()), size_t(n_ctrl) * sizeof(CtrlPt));
      }
      edges.resize(n_e3d);
      ef.read(reinterpret_cast<char*>(edges.data()), size_t(n_e3d) * sizeof(Edge3DRec));
    }
  }
  g_is_bridge_end.assign(N, 0);
  uint32_t n_ctrl_active = 0;
  for (const auto& e : edges) {
    if (e.flags & 1u) {
      if (e.u < N) g_is_bridge_end[e.u] = 1;
      if (e.v < N) g_is_bridge_end[e.v] = 1;
    }
    if ((e.flags & 2u) && e.ctrl_idx < ctrl_pts.size()) n_ctrl_active++;
  }

  // 3) 단일 무상수 물리 불변량 Φ(u) = τ_u · log10(1 + c_u) (임의 가중치·Louvain·dom/sf 0%)
  g_salience.resize(N, 0.0f);
  for (uint32_t i = 0; i < N; ++i) {
    const auto& s = g_stars[i];
    if (!s.is_conn) {
      g_salience[i] = -1.0f;
      continue;
    }
    // adelic_q는 sim_cosmic_3d의 무포화 log1p(τ_u/τ_p50) 정규화 값이므로 별도 클리핑 없이 Φ_log(u)가 된다.
    float tau = float(s.adelic_q) / 255.0f;
    float log_c = float(s.cited_log) * 0.1f;  // sim_cosmic_3d: log10(cited + 1) * 10
    g_salience[i] = tau * log_c;
  }

  // 4) 가산(Additive) 옥트리 구축 (중복 별 0개!)
  g_star_tile.assign(N, -1);
  g_tiles.reserve(512);
  std::vector<uint32_t> all_ids(N);
  std::iota(all_ids.begin(), all_ids.end(), 0);
  build_node("0", -1, 0, 0.0f, 0.0f, 0.0f, 1000.0f, std::move(all_ids));

  // 5) 엣지 배정: 봉합선(flags&1) + (평균 τ_u × 선분 길이) 상위 골격은 루트 타일("0"), 나머지는 LCA!
  const float invq = 1.0f / 32.767f;
  const float invq_n = 1.0f / 32767.0f;
  std::vector<std::pair<float, size_t>> e_rank;
  e_rank.reserve(edges.size());
  for (size_t i = 0; i < edges.size(); ++i) {
    const auto& e = edges[i];
    const auto& su = g_stars[e.u];
    const auto& sv = g_stars[e.v];
    float dx = (sv.qx - su.qx) * invq, dy = (sv.qy - su.qy) * invq, dz = (sv.qz - su.qz) * invq;
    float len = std::sqrt(dx * dx + dy * dy + dz * dz);
    float tau = (float(su.adelic_q) + float(sv.adelic_q)) * (0.5f / 255.0f);
    // 임의 계수 없이 sim_cosmic_3d 봉합선과 동일한 (평균 τ_u × ‖x_u - x_v‖) 단일 기준 사용
    float sc = (e.flags & 1u) ? (1e6f + len * tau) : (len * tau);
    e_rank.push_back({sc, i});
  }
  std::sort(e_rank.begin(), e_rank.end(), [](const auto& a, const auto& b) {
    return a.first > b.first;
  });
  auto pack_edge = [&](const Edge3DRec& e) -> SelfEdge {
    const auto& u = g_stars[e.u];
    const auto& v = g_stars[e.v];
    SelfEdge se{u.qx, u.qy, u.qz, v.qx, v.qy, v.qz, u.fld, v.fld, u.comm, v.comm, e.flags, e.er_q,
                0, 0, 0, 0};
    // 기본 뷰어와 동일한 c_e 오프셋((c_e - mid)*0.90, max lenN*0.62)을 int8[-127,127]로 무패딩 양자화
    if ((e.flags & 2u) && e.ctrl_idx < ctrl_pts.size()) {
      const auto& cp = ctrl_pts[e.ctrl_idx];
      float p0x = u.qx * invq_n, p0y = u.qy * invq_n, p0z = u.qz * invq_n;
      float p1x = v.qx * invq_n, p1y = v.qy * invq_n, p1z = v.qz * invq_n;
      float len_n = std::sqrt((p1x - p0x) * (p1x - p0x) + (p1y - p0y) * (p1y - p0y) +
                              (p1z - p0z) * (p1z - p0z));
      float max_sh = len_n * 0.62f;
      if (max_sh > 1e-5f) {
        float sx = (cp.qx * invq_n - 0.5f * (p0x + p1x)) * 0.90f;
        float sy = (cp.qy * invq_n - 0.5f * (p0y + p1y)) * 0.90f;
        float sz = (cp.qz * invq_n - 0.5f * (p0z + p1z)) * 0.90f;
        float sl = std::sqrt(sx * sx + sy * sy + sz * sz);
        if (sl > max_sh) {
          float k = max_sh / sl;
          sx *= k;
          sy *= k;
          sz *= k;
        }
        float inv_max = 127.0f / max_sh;
        se.cx = int8_t(std::clamp(std::lround(sx * inv_max), -127L, 127L));
        se.cy = int8_t(std::clamp(std::lround(sy * inv_max), -127L, 127L));
        se.cz = int8_t(std::clamp(std::lround(sz * inv_max), -127L, 127L));
      }
    }
    return se;
  };
  for (size_t rk = 0; rk < e_rank.size(); ++rk) {
    const auto& e = edges[e_rank[rk].second];
    int tid = (rk < EDGE_ROOT_CAP || (e.flags & 1u)) ? 0
                                                     : tile_lca(g_star_tile[e.u], g_star_tile[e.v]);
    g_tiles[tid].edges.push_back(pack_edge(e));
  }

  // 6) 단일 팩 바이너리 octree_tiles.bin 기록 (HTTP 206 Range 스트리밍!)
  std::ofstream pf(out_dir + "/octree_tiles.bin", std::ios::binary);
  uint64_t cursor = 0;
  uint64_t total_stars_chk = 0, total_edges_chk = 0;
  int max_d = 0;
  for (auto& t : g_tiles) {
    max_d = std::max(max_d, t.depth);
    double ts = 0.0;
    uint32_t bc = 0;
    t.star_off = cursor;
    std::vector<Star3D> buf;
    buf.reserve(t.star_ids.size());
    for (uint32_t u : t.star_ids) {
      buf.push_back(g_stars[u]);
      ts += double(g_stars[u].adelic_q) / 255.0;
      if (g_is_bridge_end[u]) bc++;
    }
    if (!buf.empty()) {
      uint64_t nbytes = uint64_t(buf.size()) * sizeof(Star3D);
      pf.write(reinterpret_cast<const char*>(buf.data()), nbytes);
      cursor += nbytes;
    }
    t.avg_tau = buf.empty() ? 0.0f : float(ts / double(buf.size()));
    t.bridge_cnt = bc;
    t.edge_off = cursor;
    if (!t.edges.empty()) {
      uint64_t nbytes = uint64_t(t.edges.size()) * sizeof(SelfEdge);
      pf.write(reinterpret_cast<const char*>(t.edges.data()), nbytes);
      cursor += nbytes;
    }
    // 개별 논문 클릭·이웃 조회용 원본 nodes.bin 인덱스 배열 (uint32, 4 B/별)
    t.idx_off = cursor;
    if (!t.star_ids.empty()) {
      uint64_t nbytes = uint64_t(t.star_ids.size()) * sizeof(uint32_t);
      pf.write(reinterpret_cast<const char*>(t.star_ids.data()), nbytes);
      cursor += nbytes;
    }
    total_stars_chk += t.star_ids.size();
    total_edges_chk += t.edges.size();
  }
  pf.close();

  // 7) manifest.json 기록 (v3: edge_b=22, c_e 상대 벡터 포함, 무상수 Φ(u) = τ_u · log10(1 + c_u))
  std::ofstream mf(out_dir + "/manifest.json");
  mf << std::fixed << std::setprecision(1);
  mf << "{\"version\":3,\"n_nodes\":" << N << ",\"n_edges\":" << n_e3d
     << ",\"tile_cap\":" << TILE_CAP << ",\"max_depth\":" << max_d
     << ",\"pack_bytes\":" << cursor << ",\"star_b\":12,\"edge_b\":22,\"idx_b\":4,\"tiles\":[\n";
  for (size_t i = 0; i < g_tiles.size(); ++i) {
    const auto& t = g_tiles[i];
    mf << "[\"" << t.key << "\"," << t.parent << "," << t.depth << ","
       << t.cx << "," << t.cy << "," << t.cz << "," << t.half << ","
       << t.star_off << "," << t.star_ids.size() << ","
       << t.edge_off << "," << t.edges.size() << ","
       << std::setprecision(3) << t.avg_tau << std::setprecision(1) << "," << t.bridge_cnt
       << "," << t.idx_off << "]"
       << (i + 1 < g_tiles.size() ? ",\n" : "\n");
  }
  mf << "]}\n";
  mf.close();

  // 8) 실제 별 분포 기반 16³ RGB8 평균 색장 2장 생성 (각 12 KB, 총 24 KB)
  std::array<std::array<float, 3>, 40> fld_lut;
  int n_fld_cols = load_field_palette(data_dir + "/meta_app.json", fld_lut);
  const std::array<std::string, 20> comm_hex = {
      "#22d3ee", "#f59e0b", "#34d399", "#fb7185", "#a78bfa",
      "#facc15", "#60a5fa", "#f472b6", "#4ade80", "#fb923c",
      "#2dd4bf", "#818cf8", "#f87171", "#38bdf8", "#a3e635",
      "#e879f9", "#fcd34d", "#5eead4", "#93c5fd", "#fda4af",
  };
  std::array<std::array<float, 3>, 21> comm_lut;
  for (size_t i = 0; i < 20; ++i) parse_hex_rgb(comm_hex[i], comm_lut[i].data());
  comm_lut[20] = {0.45f, 0.52f, 0.65f};
  bake_star_color_vol(out_dir + "/color_fld_16.bin", false, fld_lut, comm_lut);
  bake_star_color_vol(out_dir + "/color_comm_16.bin", true, fld_lut, comm_lut);

  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::cout << "=== Octree v3 build DONE in " << std::fixed << std::setprecision(2) << sec << "s ===\n"
            << "  tiles=" << g_tiles.size() << " max_depth=" << max_d
            << " stars=" << total_stars_chk << " (expect " << N << ")"
            << " edges=" << total_edges_chk << " (expect " << n_e3d << ")"
            << " c_e_active=" << n_ctrl_active << "\n"
            << "  root(0): stars=" << g_tiles[0].star_ids.size()
            << " edges=" << g_tiles[0].edges.size()
            << " avg_tau=" << std::setprecision(1) << g_tiles[0].avg_tau * 100.0 << "%"
            << " bridge_ends=" << g_tiles[0].bridge_cnt
            << " bytes=" << (g_tiles[0].star_ids.size() * 16 + g_tiles[0].edges.size() * 22) / 1024
            << " KB\n"
            << "  color_vols: fld_palette=" << n_fld_cols
            << " -> color_fld_16.bin + color_comm_16.bin (24 KB total)\n"
            << "  pack=" << std::setprecision(2) << (cursor / 1e6) << " MB\n";
  return 0;
}
