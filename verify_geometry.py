#!/usr/bin/env python3
"""ArithField README의 세 가지 비교를 재실행한다.

python3 verify_geometry.py /path/to/project
Python 3.9+ 표준 라이브러리와 C++17 컴파일러가 필요하다.
프로젝트는 읽기만 하고 빌드와 형태 실험은 임시 디렉터리에서 수행한다.
"""
import argparse
from array import array
import json
import math
import os
from pathlib import Path
import random
import statistics
import struct
import subprocess
import sys
import tempfile


def initial_placement():
    """sim_cosmic_3d.cpp의 R3를 구로 변환하기 직전, 단위 정육면체에서 비교한다."""
    phi = 1.22074408460575947536
    steps = (1 / phi, 1 / (phi * phi), 1 / (phi * phi * phi))
    n = 8192

    def scatter(points, side):
        counts = [0] * (side ** 3)
        for x, y, z in points:
            counts[(int(x*side) * side + int(y*side)) * side + int(z*side)] += 1
        return statistics.pstdev(counts)

    r3 = [tuple((0.5 + k*t) % 1 for t in steps) for k in range(1, n+1)]
    for side in (8, 16):
        reference = []
        for seed in range(30):
            rng = random.Random(seed)
            points = ((rng.random(), rng.random(), rng.random()) for _ in range(n))
            reference.append(scatter(points, side))
        print(f'R3 · {n}개 점 · {side}³칸 · 칸별 점 개수의 표준편차 '
              f'{scatter(r3,side):.4f}, 독립 균등난수 30회 평균 {statistics.mean(reference):.4f}')


def build_morph(project, exe):
    cmd = [os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-pthread',
           str(project / 'compute_morph_3d.cpp'), '-o', str(exe)]
    result = subprocess.run(cmd, stderr=subprocess.PIPE, text=True)
    # macOS의 Python 실행기가 링커보다 새 SDK를 지정한 경우에만 호환 SDK로 재시도한다.
    if (result.returncode and sys.platform == 'darwin'
            and '.tbd' in result.stderr and 'unknown architecture' in result.stderr):
        developer = subprocess.check_output(['xcode-select', '-p'], text=True).strip()
        sdk = (Path(developer) / 'SDKs' / 'MacOSX.sdk').resolve()
        if sdk.is_dir() and str(sdk) != os.environ.get('SDKROOT'):
            print(f'기본 SDK의 링커 호환 오류로 {sdk.name}에서 재시도합니다.', file=sys.stderr)
            subprocess.run(cmd + ['-isysroot', str(sdk)], check=True)
            return
    if result.stderr:
        sys.stderr.write(result.stderr)
    result.check_returncode()


def shapes(project):
    """각 중심 정점에 거리 13인 서로 다른 이웃 여섯 개를 배치한다."""
    cases = [
        ('능선', 3, [(13, 0, 0), (12, 5, 0), (12, -5, 0)]),
        ('벽', 2, [(13, 0, 0), (5, 12, 0), (5, -12, 0)]),
        ('매듭', 1, [(13, 0, 0), (0, 13, 0), (0, 0, 13)]),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        exe = d/'compute_morph_3d'
        build_morph(project, exe)
        # 중심 0과 잎 1~6만 연결한다. 실효저항 파일을 생략하면 전도도는 모두 1이다.
        (d/'nodes.bin').write_bytes(struct.pack('<II', 0x43574E31, 7) + bytes(24*7))
        (d/'adj.bin').write_bytes(struct.pack('<IIQ', 0x43574131, 7, 6)
                                  + struct.pack('<8Q', 0, 6, 7, 8, 9, 10, 11, 12)
                                  + struct.pack('<12I', 1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0))
        for name, expected, axes in cases:
            neighbors = [tuple(s*c for c in v) for v in axes for s in (1, -1)]
            assert len(set(neighbors)) == 6 and all(math.hypot(*v) == 13 for v in neighbors)
            assert all(sum(column) == 0 for column in zip(*neighbors))
            # 반경을 32767로 두면 좌표 한 단위가 길이 한 단위에 대응한다.
            records = b''.join(struct.pack('<3h6B', *pt, 0, 0, 0, 1, 0, 0)
                               for pt in [(0, 0, 0)] + neighbors)
            (d/'coords_3d.bin').write_bytes(struct.pack('<IIf', 0x43573344, 7, 32767.) + records)
            out = d/(str(expected) + '.bin')
            subprocess.run([str(exe), str(d), str(out)], check=True, stdout=subprocess.DEVNULL)
            raw = out.read_bytes()
            assert len(raw) == 15 and struct.unpack_from('<4sI', raw) == (b'CMP3', 7)
            if raw[8] & 3 != expected:
                raise ValueError(f'{name} 분류 실패')
            print(f'이웃 {axes}와 각각의 반대 방향 · {name}, 저장된 FA={(raw[8]>>2)}/63')


def map_test(project):
    """같은 논문 쌍과 좌표에서 분야·대분류 라벨을 쌍으로 묶어 섞는다."""
    data = project/'data'/'octree'
    man = json.loads((data/'manifest.json').read_bytes())
    pack = (data/'octree_tiles.bin').read_bytes()
    n = man['n_nodes']
    assert man['version'] == 3 and man['star_b'] == 12 and man['idx_b'] == 4
    xyz = [array('h', [0])*n for _ in range(3)]
    x, y, z = xyz
    labels = array('H', [0])*n
    seen = bytearray(n)
    for t in man['tiles']:
        for j, i in enumerate(struct.unpack_from(f'<{t[8]}I', pack, t[13])):
            assert not seen[i]
            seen[i] = 1
            x[i], y[i], z[i], fld, dom, _, conn = struct.unpack_from('<hhh4B', pack, t[7]+12*j)
            if conn and fld and dom:
                labels[i] = (dom << 8) | fld
    assert all(seen)
    active = array('I', (i for i, label in enumerate(labels) if label))
    pairs = []
    rng = random.Random(42)
    while len(pairs) < 300000:
        i = rng.randrange(len(active))
        j = rng.randrange(len(active))
        if i != j:
            a, b = active[i], active[j]
            dist = math.sqrt(sum((axis[a]-axis[b])**2 for axis in xyz))
            pairs.append((i, j, dist))

    def ratio(codes):
        diff = same = nd = ns = 0
        for i, j, distance in pairs:
            a, b = codes[i], codes[j]
            if (a >> 8) != (b >> 8):
                diff += distance
                nd += 1
            if (a & 255) == (b & 255):
                same += distance
                ns += 1
        return (diff/nd)/(same/ns)

    codes = [labels[i] for i in active]
    actual = ratio(codes)
    reference = []
    for seed in range(10):
        shuffled = codes.copy()
        random.Random(seed).shuffle(shuffled)
        reference.append(ratio(shuffled))
    print(f'연결 및 분류 정보가 있는 논문 {len(active):,}편 · 고정 표본 {len(pairs):,}쌍')
    print(f'다른 대분류 간 평균 거리 / 같은 분야 내 평균 거리 {actual:.4f}배, '
          f'라벨을 섞은 대조군 10회 평균 {statistics.mean(reference):.4f}배 '
          f'({min(reference):.4f}~{max(reference):.4f}배)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path, nargs='?', default=Path.cwd())
    parser.add_argument('--skip-cpp', action='store_true', help='C++ 형태 분류 실험만 생략')
    args = parser.parse_args()
    initial_placement()
    if not args.skip_cpp:
        shapes(args.project.resolve())
    map_test(args.project.resolve())
