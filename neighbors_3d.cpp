// neighbors_3d.cpp — 2D 좌표/render_tiles 의존성이 전혀 없는 순수 3D 이웃 조회 도구
//
// 사용법:
//   ./neighbors_3d <nodes.bin> <adj.bin> <observers.bin> <self_idx>
//
// 동작 원리:
//   1) 서버가 SQLite PK(oa_id -> idx)로 구한 self_idx를 받아 O(1)로 직접 인용 이웃(adj.bin) 조회
//   2) observers.bin(하이퍼에지, 12MB)을 순차 mmap 스캔해 동시인용 횟수 집계
//   3) 2D x/y 좌표 및 볼록껍질(hulls) 없이 3D 뷰어가 필요한 메타 필드만 JSON으로 출력

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#pragma pack(push, 1)
struct RawNodeHeader {
  uint32_t magic;  // 0x43574E31 "CWN1"
  uint32_t n_nodes;
};
struct RawNode {
  uint64_t oa_id;
  uint32_t cited;
  float fwci;
  uint16_t year;
  uint8_t dom;
  uint8_t fld;
  uint16_t sf;
  uint8_t layer;
  uint8_t flags;
};
struct AdjHeader {
  uint32_t magic;  // 0x43574131 "CWA1"
  uint32_t n_nodes;
  uint64_t n_undir_edges;
};
struct ObsHeader {
  uint32_t magic;  // 0x43574F31 "CWO1"
  uint32_t n_nodes;
  uint32_t n_events;
  uint32_t total_refs;
};
#pragma pack(pop)

// 읽기 전용 mmap 래퍼 (소멸 시 자동 munmap/close)
struct MappedFile {
  void* ptr = nullptr;
  size_t sz = 0;
  int fd = -1;

  bool open_file(const std::string& path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
      ::close(fd);
      fd = -1;
      return false;
    }
    sz = static_cast<size_t>(st.st_size);
    ptr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
      ptr = nullptr;
      ::close(fd);
      fd = -1;
      return false;
    }
    return true;
  }

  ~MappedFile() {
    if (ptr) ::munmap(ptr, sz);
    if (fd >= 0) ::close(fd);
  }
};

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "Usage: neighbors_3d <nodes.bin> <adj.bin> <observers.bin> <self_idx>\n";
    return 1;
  }
  const std::string nodes_path = argv[1];
  const std::string adj_path = argv[2];
  const std::string obs_path = argv[3];
  const char* idx_str = argv[4];
  char* endp = nullptr;
  const unsigned long long parsed_idx = std::strtoull(idx_str, &endp, 10);
  if (!idx_str[0] || (endp && *endp != '\0')) {
    std::cout << "{}\n";
    return 0;
  }

  MappedFile mf_nodes, mf_adj, mf_obs;
  if (!mf_nodes.open_file(nodes_path) || !mf_adj.open_file(adj_path)) {
    std::cout << "{}\n";
    return 0;
  }
  if (mf_nodes.sz < sizeof(RawNodeHeader) || mf_adj.sz < sizeof(AdjHeader)) {
    std::cout << "{}\n";
    return 0;
  }

  const auto* nh = reinterpret_cast<const RawNodeHeader*>(mf_nodes.ptr);
  const auto* ah = reinterpret_cast<const AdjHeader*>(mf_adj.ptr);
  if (nh->magic != 0x43574E31u || ah->magic != 0x43574131u || nh->n_nodes != ah->n_nodes) {
    std::cout << "{}\n";
    return 0;
  }

  const uint32_t N = nh->n_nodes;
  if (parsed_idx >= N) {
    std::cout << "{}\n";
    return 0;
  }
  const uint32_t self_idx = static_cast<uint32_t>(parsed_idx);

  const size_t need_nodes = sizeof(RawNodeHeader) + static_cast<size_t>(N) * sizeof(RawNode);
  const size_t need_adj_off = sizeof(AdjHeader) + static_cast<size_t>(N + 1) * sizeof(uint64_t);
  if (mf_nodes.sz < need_nodes || mf_adj.sz < need_adj_off) {
    std::cout << "{}\n";
    return 0;
  }

  const auto* raw = reinterpret_cast<const RawNode*>(
      reinterpret_cast<const uint8_t*>(mf_nodes.ptr) + sizeof(RawNodeHeader));
  const auto* adj_off = reinterpret_cast<const uint64_t*>(
      reinterpret_cast<const uint8_t*>(mf_adj.ptr) + sizeof(AdjHeader));
  const auto* adj_data = reinterpret_cast<const uint32_t*>(adj_off + (N + 1));
  const uint64_t total_adj = adj_off[N];
  const uint64_t p0 = adj_off[self_idx];
  const uint64_t p1 = adj_off[self_idx + 1];

  // 파일 경계를 넘지 않도록 안전 검증
  if (p0 > p1 || p1 > total_adj ||
      need_adj_off + total_adj * sizeof(uint32_t) > mf_adj.sz) {
    std::cout << "{}\n";
    return 0;
  }

  // 1) 직접 인용 이웃: 영향력(FWCI*40 + 피인용) 내림차순 상위 90개
  std::vector<uint32_t> dir_nbs;
  dir_nbs.reserve(static_cast<size_t>(p1 - p0));
  for (uint64_t p = p0; p < p1; ++p) {
    const uint32_t j = adj_data[p];
    if (j < N && j != self_idx) dir_nbs.push_back(j);
  }
  std::sort(dir_nbs.begin(), dir_nbs.end(), [&](uint32_t a, uint32_t b) {
    return (raw[a].fwci * 40.0f + raw[a].cited) > (raw[b].fwci * 40.0f + raw[b].cited);
  });
  if (dir_nbs.size() > 90) dir_nbs.resize(90);

  // 2) 동시인용 이웃: observers.bin 하이퍼에지 순차 스캔 집계 (상위 90개)
  std::unordered_map<uint32_t, uint32_t> co_cnt;
  if (!obs_path.empty() && mf_obs.open_file(obs_path) && mf_obs.sz >= sizeof(ObsHeader)) {
    const auto* oh = reinterpret_cast<const ObsHeader*>(mf_obs.ptr);
    const size_t off_bytes = sizeof(ObsHeader) + static_cast<size_t>(oh->n_events + 1) * sizeof(uint32_t);
    if (oh->magic == 0x43574F31u && oh->n_nodes == N && oh->n_events > 0 && off_bytes <= mf_obs.sz) {
      const auto* ob_off = reinterpret_cast<const uint32_t*>(
          reinterpret_cast<const uint8_t*>(mf_obs.ptr) + sizeof(ObsHeader));
      const auto* ob_refs = ob_off + (oh->n_events + 1);
      const size_t max_refs = (mf_obs.sz - off_bytes) / sizeof(uint32_t);
      for (uint32_t ei = 0; ei < oh->n_events; ++ei) {
        const uint32_t s = ob_off[ei];
        const uint32_t e = ob_off[ei + 1];
        if (s > e || e > max_refs) continue;
        bool found = false;
        for (uint32_t p = s; p < e; ++p) {
          if (ob_refs[p] == self_idx) {
            found = true;
            break;
          }
        }
        if (!found) continue;
        for (uint32_t p = s; p < e; ++p) {
          const uint32_t j = ob_refs[p];
          if (j < N && j != self_idx) co_cnt[j]++;
        }
      }
    }
  }

  std::vector<std::pair<uint32_t, uint32_t>> co_list(co_cnt.begin(), co_cnt.end());
  std::sort(co_list.begin(), co_list.end(), [&](const auto& a, const auto& b) {
    if (a.second != b.second) return a.second > b.second;
    return (raw[a.first].fwci * 40.0f + raw[a.first].cited) >
           (raw[b.first].fwci * 40.0f + raw[b.first].cited);
  });
  if (co_list.size() > 90) co_list.resize(90);

  // 각 노드의 연결 차수는 adj.bin 오프셋 차이로 O(1) 계산
  auto emit_node = [&](uint32_t idx, int cnt = -1) {
    const auto& rn = raw[idx];
    const uint64_t deg = adj_off[idx + 1] - adj_off[idx];
    std::cout << "{\"id\":\"W" << rn.oa_id << "\",\"deg\":" << deg
              << ",\"year\":" << rn.year << ",\"cited\":" << rn.cited
              << ",\"fwci\":" << rn.fwci << ",\"dom\":\"" << int(rn.dom)
              << "\",\"fld\":\"" << int(rn.fld) << "\",\"sf\":\"" << int(rn.sf) << "\"";
    if (cnt >= 0) std::cout << ",\"cnt\":" << cnt;
    std::cout << "}";
  };

  std::cout << "{\"self\":";
  emit_node(self_idx);
  std::cout << ",\"direct\":[";
  for (size_t i = 0; i < dir_nbs.size(); ++i) {
    if (i) std::cout << ",";
    emit_node(dir_nbs[i]);
  }
  std::cout << "],\"cocite\":[";
  for (size_t i = 0; i < co_list.size(); ++i) {
    if (i) std::cout << ",";
    emit_node(co_list[i].first, static_cast<int>(co_list[i].second));
  }
  std::cout << "]}\n";
  return 0;
}
