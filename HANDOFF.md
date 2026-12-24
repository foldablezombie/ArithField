# ArithField — 개발 인수인계 문서

> **Arithmetic Structures and Vector Geometry for Self-Organizing Networks**<br/>
> 산술적 구조와 벡터·텐서 기하에 기반한 자기조직화 네트워크 엔진
>
> 이 문서는 원본 그래프가 있는 개발 환경의 수식, 바이너리 형식, 실험 기록을 담고 있습니다.
> 배포 파일만으로 지도를 열려면 [README의 빠른 시작](./README.md#quickstart)을 참고하세요.

---

## 1. 프로젝트 개요 및 핵심 철학

- **ArithField**는 산술적 구조와 벡터·텐서 기하를 결합해 그래프를 3차원에 배치합니다. 현재 응용 사례는 OpenAlex 논문 **100만 편**을 옥트리 스트리밍과 WebGL2로 탐색하는 인용 지도입니다.
- **절대 원칙 (코드·수식 설계 기준)**:
  1. **외부 라벨 0%**: `Louvain`·`dom`·`fld` 라벨은 물리 법칙, `adelic_q`, 옥트리 승격, 구조·도약 지표에 넣지 않습니다(오직 사후 검증·시각화 색상·UI 표시용).
  2. **무난수(결정론)**: 시뮬레이터에서 `<random>`/`mt19937`을 완전히 제거했고, 초기 구면·`L1→L0` 분리·지터·고아 헤일로 모두 단일 `R₃` 저불일치 수열(`x⁴ = x + 1`, `φ₃ ≈ 1.220744`)을 씁니다.
  3. **하나의 기하량이 끝까지 관통**: 한 번의 이웃 누적합에서 나온 `τ_u → T_u · G_u`가 물리 법칙(`μ`, 리만 측지선), 관측 불변량(`q`, `Φ_log`), 옥트리 스트리밍, 구조 필터(`Westin`, `FA`), 이종 도약(`Nov_geom`)을 모두 관통합니다.
  4. **수식은 엔진에, 질문은 표면에, 근거는 카드에**: 내부 수식을 일반인에게 그대로 노출하지 않고, 직관적 질문형 버튼 + `①~⑤` 캔버스 핀 + 접이식 `지표 상세 ▸`로 양립시킵니다.
  5. **정직한 감사 게이트**: 아이디어가 그럴싸해도 반드시 `100만` 편 실제 데이터로 유한차분(FD)/상관/Top-10 오탐을 먼저 검증하고, 실패하면 UI·물리에서 과감히 제외합니다.

---

## 2. 디렉터리 구조 및 용량

- **ArithField 프로젝트 루트** (`.`, 원본 데이터 포함 시 약 `557M`)
  - `sim_cosmic_3d.cpp` / `sim_cosmic_3d` (`171K` / `340K`) — 3D 물리 시뮬레이터 (`mera2` 모드, `~200.8s`)
  - `build_octree_3d.cpp` / `build_octree_3d` (`21K` / `77K`) — Octree v3 가산 타일 패커 (`~0.20s`, `octree_tiles.bin` `19.10 MB`)
  - `compute_morph_3d.cpp` / `compute_morph_3d` (`8.4K` / `57K`) — `T_u` 고유값 Westin (2002) 구조·`FA` 사이드카 생성기
  - `compute_insights_3d.cpp` / `compute_insights_3d` (`7.5K` / `42K`) — 순수 수식(`Nov_geom`, `Φ̇_log`, `Φ̈_log`) 사이드카 생성기
  - `mark_noise_insights.py` (`4.0K`) — `insights_3d.bin` 상위 2비트에 메타데이터·기관 엔티티·저인용(`cited < 50`) 정밀 표기
  - `neighbors_3d.cpp` / `neighbors_3d` (`7.3K` / `56K`) — `mmap` 기반 이웃 조회 (2D 의존성 0)
  - `server_3d.py` (`28K`) — 독립 HTTP + `HTTP 206` 범위 서버 (`port 8768`, `/octree` → `/?stream=1`, `/api/titles_idx` 포함)
  - `index.html` (`266K`) — 통합 WebGL2 뷰어 (`/` 전체 1M 적재, `/?stream=1` 옥트리 스트리밍 + 4목적 탐색 UX)
  - `data/` (`556M`)
    - 읽기 전용 원본: `nodes.bin` (`23M`), `adj.bin` (`134M`), `observers.bin` (`12M`), `eff_res.bin` (`7.6M`), `louvain.bin` (`3.8M`), `louvain_meta.json` (`6.5K`), `meta_app.json` (`274K`), `meta.sqlite` (`334M`)
    - 생성 산출물: `coords_3d.bin` (`11M`), `edges_3d.bin` (`2.0M`), `density_3d.bin` (`32K`), `meta_3d.json` (`2.3K`), `morph_3d.bin` (`977K`), `insights_3d.bin` (`7.6M`), `octree/`
- 원본 데이터는 `data-local/`에 따로 보관합니다. API 키와 원본 데이터는 버전 관리에서 제외합니다.

---

## 3. 살아 있는 핵심 수식 (전체 파이프라인)

### (1) 물리 시뮬레이션 (`sim_cosmic_3d.cpp`, `mera2`)
- **2계층 MERA + Disentangler + `Morton3D gap-varint`**: `L0(951,533, 3,312만 간선) → L1(242,676, 796만 간선)`, `L1 ≡ L0` 단일 물리 법칙(`fixed_p1=true`, `p2_end`/`d/160` 상전이 제거).
- **단위 배수 `1.0` 보존 화학퍼텐셜 (`64³ C¹ TSC`)**:
  `μ(X) = log1p(ρ·scale) · (1 - γ·𝒯(X)) / (1 + λ·τ̄(X))` (`tanh(τ_u/τ_ref)`, `reg = m_tot/64³`, `t_eps2 = tmean²`).
- **단일 행렬 `TSC` 조석 수반 FFT**: `compute_tidal_adjoint_exact` + 양의 `1×` `sample_grad_pos`로 기존 `D_j↔TSC` 불일치·음수 부호 버그를 수정 (`FD ratio = +1.0005 ~ +1.0021`).
- **부피 보존 리만 측지선 + 2차 반암시적 중점 Verlet (`A10`, `Sym3R3`)**:
  `G̃_u⁻¹ = adj(G_u) / det(G_u)^{2/3}` (`det ≡ 1`), 추가 엣지 패스 0회로 `Γ̃(v_mid, v_mid)` 고정점 2회 수렴.
- **자동 시간 스텝**: `ω_eff = √(Σ|a|²/Σ|x|²)`, `v_damp = exp(-√ω_eff)`, `dt = 0.5 · v_damp` (고정 스텝·속도 클램프 제거).
- **라이브 기준 지표**: `void=70.78%`, `d4/sf=3.41x`, `d4/fld=2.53x`, `r10/r50=0.631` (`r50=472.5`), `corr(τ_∞, T_cross)=0.5414` (무`conf`), `max_gl=120.1/158.5`, `max_kvar=13.28/11.41`, `fp_res=0.000358/0.000516`, `clamp=2,465`, `Top100 ≥850 = 0/100`, `sat255=1`.

### (2) 관측·옥트리 통일 불변량 (`adelic_q` / `Φ_log`)
- **삼중 무포화 불변량** (필드명 `adelic_q`는 역사적 명칭이며 엄밀한 수체 아델릭 곱 공식이 아닌 **`phi3` 삼중 로그 합**):
  `q(u) ∝ log1p(τ_∞ / p50_∞) + log1p((1 - C_u) / p50_c) + log1p(LCA_h / p50_h)` (`H=28`, 강삼각부등식 위반 `0`, `corr(q,T_louv)=0.565`, `corr(q,T_fld)=0.459`, `P@1000(T_louv≥0.2)=0.987`, `d≤3 top100=2`).
- **옥트리 승격·경계 다리 통일 점수**: `Φ_log(u) = (q(u) / 255) · log10(1 + c_u)`.
- **Octree v3**: `474` 타일, `max_depth=5`, `140,796` 자기완결 `22 B` 엣지(`c_e_active=7,506`), `root(0)=566 KB` (`τ_u 75.4%`, `232` 봉합선 끝점), 상위 `600` 경계 다리 전량 `root(0)`에 이미 승격됨.

### (3) 응력 텐서 `T_u` 고유값 형태 분류 (`morph_3d.bin`, `977 KB`)
- 수렴 좌표의 `T_u = (1/Σw) Σ w·d·(d̂⊗d̂)` (`deg >= 3`) 고유값 `l1 >= l2 >= l3 >= 0`를 해석적 Vieta 공식으로 구한 뒤 **Westin (2002) 대칭 심플렉스**(`C_L + C_P + C_S ≡ 1`)로 분류:
  `C_L = (l1-l2)/tr`, `C_P = 2(l2-l3)/tr`, `C_S = 3·l3/tr`, `FA = √(1.5·Σ(li-l̄)² / Σli²)`.
- 분포: `deg<3` **96,976** (`mean_q=19.8`) · `매듭(S)` **118,068** (`108.8`, `FA p50=0.54`) · `벽/계면(P)` **186,274** (`117.6`, `FA p50=0.67`) · `능선(L)` **598,682** (`126.5`, `FA p50=0.87`).
- 숨은 다리(`q≥121, cit<500`) 비율이 `8.3% → 9.4% → 17.5% → 22.6%`로 구조별 단조 상승.
- **`FA`가 계단식 분리**(`매듭 p90=0.65`, `벽 p50=0.67`, `능선 p10=0.73`)되므로 단일 최소값 슬라이더 대신 **듀얼 범위 슬라이더(`0–100%`)** 사용.

### (4) 순수 수식 도약·유속 지표 (`insights_3d.bin`, `7.63 MB`)
- 외부 분야 라벨(`fld`) 행렬·`FWCI`·`2020–2024` 하드컷을 모두 제거하고 닫힌 수식 2개로 교체 완료:
  - **기하적 이종 도약**: `Nov_geom(u) = log(d_90(u) / d_50(u))` (`nov_p90=2.595`, `q_p50=0.482`, `geom_jump=30,918`).
    - 검증: `corr(d_90, uz_tail)=0.5080`, `corr(d_50, uz_med)=0.4135`, `corr(Nov_geom, q)=-0.1164` (`q`와 직교하는 독립 축!).
  - **가교 일률 / 가속**: `Φ̇_log(u) = (q/255)·log10(1 + c_u / (1 + Δt))`, `Φ̈_log(u) = (q/255)·log10(1 + c_u / (1 + Δt)²)` (`Δt = max(0, 2026 - year)`, `acc_p90=0.572`, `rising_flux=67,294`).
    - 검증: `2015–2024`에서 `corr(Φ̇_log, log1p(FWCI)·q) = 0.5467`. 기존에 `FWCI` 결측/저평가로 밀려난 *SciPy 1.0*, *NumPy*, *R* 복원 및 `2025/2026` 노이즈 0건.
- **정밀 메타데이터·저인용 비트 (`mark_noise_insights.py`)**:
  - `bit6` (`meta_noise = 237`): 결측(`null`, 인용 24,326건 포함), 정오표·철회·목차·저널명 단독 통권, `Approved for Public Release`, 3단어 이상 순수 기관명 단독 항목(`IAEA`, `ILO` 등). 단, `MicroRNAs`/`Q-learning`/`R2`/`Q`/`Editorial: ...`/빈 저자 명논문은 오탐 방지 위해 보호.
  - `bit7` (`cited < 50 = 87,330`). 합집합 **`87,552건`**. 뷰어 **기본값 ON(`uExcludeNoise=1`)** 제외, `세부 조정 ▸`에서 토글 가능.

---

## 4. 여태까지의 의사결정 흐름 (기각·제거·개선 이력)

1. **물리 엔진 안정화 및 승격**: 조석 수반 `FD ratio` 음수 버그 수정, `<random>` 제거(`R₃`), `L1≡L0`, 단위 배수 `1.0`, `A10` Verlet 프로모션. CPU `B2_B_EVENTS`는 `+45s` 비용 대비 이득 작아 **Metal GPGPU 병렬화 시점으로 보류**.
2. **디스크 정리**: 2D·중복·실험 데이터 정리(`1.30 GB real → 578 MB`, `-55.6%`).
3. **UI 불필요 요소 제거**: `성운` 레이마칭(`-139`줄), `옥트리` 디버그 박스(`-82`줄) 삭제, `◎ 초기화`를 원점 `(0,0,0)`으로 단순화, 접이식 우상단 알약 버튼화, **보이는 별 전용 피킹**(`streamLoadedMask` 1 MB), `경계 다리` 브레드크럼 실시간 표시 수(`· X / 600편 표시`).
4. **기각된 학술 지표 (절대 무검증 재도입 금지)**:
   - `Forman-Ricci`, `Arakelov`, `Ihara/Hashimoto`, 지수 `d₂`.
   - **무방향 그래프 + `year` 근사 `CD Index` (`D_local`)**: 계승/축적형(`-1.00`: *ShuffleNet*, *VASPKIT*, *ESC Guidelines*)은 잘 잡았으나, 파괴형(`+1.00`)에서 **교과서·매뉴얼**(*DSM-5*, *Molecular Cloning*, *Cochrane Handbook*, *Boundary-Layer Theory*)을 오탐하고 *Attention*(`-0.15`)·*BERT*(`0.04`)·*ResNet*(`-0.39`)을 놓쳐 **제외**.
   - **초기 `Uzzi(fld)` / `2020–2024 & FWCI≥p90` 하드컷**: 실제 검증 결과 동작은 좋았으나(`건설적 재조합 DNA`, `AlphaFold`), 외부 라벨·`FWCI` 결측·연도 하드컷을 제거한 **`Nov_geom`·`Φ̇_log`·`Φ̈_log` 순수 수식으로 최종 대체**.
5. **UX 개편 (직관성 개선)**:
   - 1차: 엔지니어 용어(`선별 단계`, `장력 q`, `T_u`, `FA`) 숨기고 3계층(프리셋 + Top-5 + 접이식 `세부 조정 ▸` + `#info-card` 역할 배지/`지표 상세 ▸`) 도입.
   - 2차: 겹치는 은유 버튼 7개(`허브/다리/숨은 다리/낯선 결합/신흥 가교/접촉면`)를 명확한 **`전체` + 4목적 버튼(`대표 핵심 / 분야 연결 / 이종 융합 / 최근 주목`) + `저인용(<500)만 보기` 토글 + 3D 캔버스 `①~⑤` 번호 핀 ↔ Top-5 1:1 호버·클릭 연동**으로 최종 단순화.

---

## 5. 현재 UI/UX 및 바이너리 스키마 요약

### 바이너리 헤더·레코드
- `coords_3d.bin`: 12B `<4sIf` (`magic=b'D3WC'`, `n=1000000`, `radius=1000.0f`) + `n` × 12B `<3h6B` (`qx, qy, qz, fld, dom, cited_log, is_conn, comm, adelic_q`). 좌표 = `q * (radius / 32767.0)`. 연결 중앙값: `q_p50=121/255`, `cited_log_p50=27 (≈ 인용 500)`.
- `morph_3d.bin`: 8B `<4sI` (`magic=b'CMP3'`, `n`) + `n` × `uint8` (`low 2b`: `0=deg<3, 1=매듭, 2=벽, 3=능선`; `high 6b`: `FA ∈ [0, 63]`). GPU `location = 4`에 raw 1B 그대로 업로드(추가 데이터 0 B).
- `insights_3d.bin`: 8B `<4sI` (`magic=b'INS3'`, `n`) + `n` × 8B `<H6B` (`year`, `phi_rate_q [0..4.0]`, `deg_q`, `nov_g_q [0..5.5]`, `phi_acc_q [0..3.5]`, `flags`, `pad`). GPU `location = 5`에 `(flags, yearBucket)` 2B만 업로드.
  - `flags`: `bit0=deg>=5`, `bit1=geom_jump`, `bit2=rising_flux`, `bit3=deg>=15`, `bit4=deg>=30`, `bit5=classic_bridge`, `bit6=meta_noise`, `bit7=cited<50`.
- `nodes.bin`: 8B `<II` + `n` × 24B (`oa_id u64, cited u32, fwci f32, year u16, dom u8, fld u8, sf u16, layer u8, flags u8`).
- `adj.bin`: 16B `<IIQ` + `(n+1)` u64 offsets + `2*n_undir` u32 CSR (무방향).
- `meta.sqlite`: `papers(oa_id, idx, title, authors, year, cited, fwci, dom, fld, sf, topic, layer)`, FTS5 `papers_fts`, 인덱스 `idx_papers_idx`·`idx_papers_topic`.

### 실행 중인 HTTP API (`server_3d.py`, port `8768`)
- `/api/octree/manifest`, `/api/octree/pack` (`HTTP 206`), `/api/octree/bridges` (상위 600 + 250 분과 중심)
- `/api/data/{meta_3d.json, coords_3d.bin, nodes.bin, density_3d.bin, edges_3d.bin, morph_3d.bin, insights_3d.bin, louvain_meta.json}`
- `/api/titles` (`oa_id` 최대 40건), `/api/titles_idx` (`idx` 최대 40건 + `year`, `cited`), `/api/neighbors_idx`, `/api/paper_pos`, `/api/search`, `/api/topic_ids`

### 검증된 최신 라이브 결과 (`http://127.0.0.1:8768/?stream=1&v=pure_pins`)
- 콘솔·WebGL·HTTP 오류 `0`, `47–57 fps` (최종 `51 fps`), `전체 우주` 기본 정제 `153,753편 표시 중`.
- `대표 핵심` (`11,715`): *Random Forests*, *Scikit-learn*, *GLOBOCAN 2020*, *Deep learning*, *XGBoost*
- `분야 연결` (`47,931`): *VMD*, *SHELX*, *SHELX-90*, *SPH*, *Louvain*
- `분야 연결 · 저인용` (`8,705`): *ML in Astronomy*, *Data Mining & ML in Astronomy*, *Societal Implications of Nanoscience* 등
- `최근 주목` (`28,340`): *PRISMA 2020*, *SciPy 1.0*, *NumPy*, *AlphaFold 3*, *AlphaFold*
- `이종 융합` (`7,311`): *Laser-tattoo removal*, *CMS experiment*, *TMVA*, *Gaussian process for stellar activity*, *Homological Algebra*

---

## 6. 표준 실행·재생성 명령

```bash
# 원본 그래프와 meta.sqlite를 data-local/에 준비한 뒤 프로젝트 루트에서 실행
DATA=./data-local

# 1) 시뮬레이션 재실행 (~200.8s, -framework Accelerate 필수)
clang++ -O3 -std=c++17 -Wall -Wextra -pthread sim_cosmic_3d.cpp -framework Accelerate -o sim_cosmic_3d
./sim_cosmic_3d "$DATA" 9999999 195 mera2 42 60 0.45 0.45 28 100

# 2) 옥트리 v3 및 사이드카 재생성 (~2s 합계)
clang++ -O3 -std=c++17 -Wall -Wextra build_octree_3d.cpp -o build_octree_3d && ./build_octree_3d "$DATA"
clang++ -O3 -std=c++17 -Wall -Wextra -pthread compute_morph_3d.cpp -o compute_morph_3d && ./compute_morph_3d "$DATA" "$DATA"/morph_3d.bin
clang++ -O3 -std=c++17 -Wall -Wextra -pthread compute_insights_3d.cpp -o compute_insights_3d && ./compute_insights_3d "$DATA" "$DATA"/insights_3d.bin
python3 mark_noise_insights.py "$DATA"

# 3) 이웃 조회기 빌드 및 서버 실행
clang++ -O3 -std=c++17 -Wall -Wextra neighbors_3d.cpp -o neighbors_3d
python3 -u server_3d.py --data "$DATA" --port 8768
```

---

## 7. 알려진 소소한 한계 및 다음 작업 후보

- **3D `①~⑤` 번호 핀 겹침**: `이종 융합` 초기 각도에서 `3`번(`TMVA`)이 `2`번(`CMS`) 뒤에 가려질 수 있음 → 화면 좌표 기준 최소 반경 충돌 회피(약간의 스프링 오프셋) 추가 가능.
- **이웃 목록의 시간 축 분리**: `#info-card`는 현재 `직접 인용 이웃` / `동시인용 이웃`으로 나뉘어 있음 → `Connected Papers`처럼 발행 연도 기준 `선행 연구(과거)` / `후속 연구(미래)`로 분리하면 계보 직관성이 더 좋아짐.
- **연도 히스토그램 브러싱 바**: `insights_3d.bin`에 이미 모든 `year`가 있으므로 하단 미니 타임라인 스크러버 추가 가능.
- **기본 `/` 뷰어 동기화**: 4목적 탐색 UX·사이드카는 현재 `/?stream=1` 전용이며 `/` 전체 적재 모드는 기존 그대로 유지됨.
- **Metal GPGPU 병렬화**: 보류된 `B2_B_EVENTS`와 `sim_cosmic_3d` 가속 시, `gap-varint` 대신 비압축 CSR(`~132 MB`) + `float4` 정점 + Kahan/Neumaier 합산 사용 권장(Metal은 빠른 네이티브 `fp64` 미지원).
