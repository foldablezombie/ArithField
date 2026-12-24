#!/usr/bin/env python3
"""insights_3d.bin의 flags 상위 2비트에 메타데이터성/저인용 문서를 정밀 표기한다.

- bit6 (64)  : 메타데이터성·결측·저널통권·순수 기관명 단독 항목 (오탐 방지 규칙 적용)
- bit7 (128) : 저인용 문서 (cited < 50)
"""
import re
import sqlite3
import struct
import sys

# 제목 전체가 더미/출판 메타데이터 단어인 경우 (R2, Q, Introduction 등 정상 연구 제외)
DUMMY_TITLES = {
    "",
    "null",
    "none",
    "untitled",
    "n/a",
    "na",
    "unknown",
    "no title",
    "editorial",
    "erratum",
    "corrigendum",
    "errata",
    "retraction",
    "retracted",
    "table of contents",
    "front matter",
    "back matter",
    "contents",
    "index",
    "preface",
    "foreword",
    "acknowledgements",
    "acknowledgments",
    "book review",
    "abstract",
}

# 정오표/철회/목차/학회 통권/저널명 단독/군사 배포문 등 정밀 패턴
# (주의: 'Editorial: ...'에는 역사적 명논설이 포함되므로 제외하지 않음)
META_PREFIX_RE = re.compile(
    r"^(?:erratum\s*[:\-]|errata\s*[:\-]|corrigendum\s*[:\-]|correction\s*[:\-]|"
    r"retraction\s*[:\-]|retracted\s*[:\-]|retracted article\s*[:\-]|book review\s*[:\-]|"
    r"front matter\b|back matter\b|table of contents\b|author index\b|subject index\b|"
    r"list of\s+(?:figures|tables|contributors|abbreviations|publications)\b|"
    r"proceedings of the \d+|journal of\s+[a-z\s&]+$)",
    re.I,
)
META_CONTAINS_RE = re.compile(r"approved for public release;\s*distribution is unlimited", re.I)

# 최소 3단어 이상의 순수 기관명 단독 제목 (예: "International Labour Organization")
PURE_ORG_RE = re.compile(
    r"^(?:international|world|united nations|national|european|american|british|royal|global)\s+"
    r"(?:[a-z]+\s+){1,4}"
    r"(?:organization|organisation|agency|association|society|commission|institute|bureau|"
    r"bank|council|union|foundation|committee|federation|board)"
    r"(?:\s*\([A-Z0-9\-]+\))?$",
    re.I,
)


def is_meta_noise(title: str, authors: str) -> bool:
    t = (title or "").strip()
    tl = t.lower()
    al = (authors or "").strip().lower()
    if tl in DUMMY_TITLES or al in ("null", "none"):
        return True
    if META_PREFIX_RE.search(t) or META_CONTAINS_RE.search(t):
        return True
    if PURE_ORG_RE.match(t):
        return True
    return False


def main() -> int:
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <data_dir>", file=sys.stderr)
        return 2
    data_dir = sys.argv[1]
    ins_path = f"{data_dir}/insights_3d.bin"
    db_path = f"{data_dir}/meta.sqlite"

    with open(ins_path, "rb") as f:
        header = f.read(8)
        magic, n = struct.unpack("<4sI", header)
        if magic != b"INS3":
            raise RuntimeError(f"Unexpected magic: {magic!r}")
        buf = bytearray(f.read(n * 8))

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    c_meta = 0
    c_low = 0
    c_both = 0
    c_em_drop = 0
    c_uz_drop = 0

    for idx, title, authors, cited in cur.execute("SELECT idx, title, authors, cited FROM papers"):
        if idx < 0 or idx >= n:
            continue
        off = idx * 8 + 6
        fl = buf[off] & 0x3F  # 기존 bit0..bit5 유지, bit6..bit7 재계산
        meta_bad = is_meta_noise(title, authors)
        low_cit = int(cited or 0) < 50
        if meta_bad:
            fl |= 64
            c_meta += 1
        if low_cit:
            fl |= 128
            c_low += 1
        if meta_bad or low_cit:
            c_both += 1
            if fl & 4:
                c_em_drop += 1
            if fl & 2:
                c_uz_drop += 1
        buf[off] = fl
    conn.close()

    with open(ins_path, "wb") as f:
        f.write(header)
        f.write(buf)

    print(
        f"Patched {ins_path}: n={n:,} | meta_noise={c_meta:,} | low_cit(<50)={c_low:,} "
        f"| excluded_union={c_both:,} | em_dropped={c_em_drop:,} | uz_dropped={c_uz_drop:,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
