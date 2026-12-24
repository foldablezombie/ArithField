#!/usr/bin/env python3
"""
server_3d.py — ArithField 3D 뷰어 및 옥트리 스트리밍 서버

특징:
  - render_tiles / coords_hull.bin / coords_direct.bin / tiles_* / nebula_* / adelic.bin 미사용
  - /api/neighbors: SQLite PK(oa_id -> idx) + 순수 C++ neighbors_3d(mmap) 호출
  - /api/meta: 2D 필드를 제거한 data/meta_app.json 제공
  - /api/data/*: 3D 전용 바이너리/메타만 명시적 허용 목록으로 서빙 (SQLite·소스 노출 차단)

엔드포인트:
  - GET /  |  GET /index.html
  - GET /api/meta
  - GET /api/data/<meta_3d.json|coords_3d.bin|nodes.bin|density_3d.bin|edges_3d.bin|louvain_meta.json>
  - GET /api/search?q=...
  - GET /api/topic_ids?tp=T...
  - GET /api/neighbors?id=W...
  - GET /api/neighbors_idx?idx=<n>
  - GET /api/paper_pos?id=W... | ?idx=<n> | ?ids=W1,W2,...
  - GET /api/octree/manifest | /api/octree/pack (HTTP 206) | /api/octree/bridges
"""

import argparse
import json
import math
import mmap
import os
import re
import sqlite3
import struct
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
NEIGHBORS_BIN = os.path.join(HERE, "neighbors_3d")
INDEX_HTML = os.path.join(HERE, "index.html")
FTS_SAFE_RE = re.compile(r"[^\w\s가-힣]+", re.UNICODE)

ALLOWED_DATA = {
    "meta_3d.json": "application/json",
    "coords_3d.bin": "application/octet-stream",
    "nodes.bin": "application/octet-stream",
    "density_3d.bin": "application/octet-stream",
    "edges_3d.bin": "application/octet-stream",
    "morph_3d.bin": "application/octet-stream",
    "insights_3d.bin": "application/octet-stream",
    "louvain_meta.json": "application/json",
}


def make_handler(data_dir):
    meta_path = os.path.join(data_dir, "meta_app.json")
    coords_path = os.path.join(data_dir, "coords_3d.bin")
    nodes_path = os.path.join(data_dir, "nodes.bin")
    adj_path = os.path.join(data_dir, "adj.bin")
    obs_path = os.path.join(data_dir, "observers.bin")
    db_path = os.path.join(data_dir, "meta.sqlite")
    octree_dir = os.path.join(data_dir, "octree")
    octree_manifest = os.path.join(octree_dir, "manifest.json")
    octree_pack = os.path.join(octree_dir, "octree_tiles.bin")
    octree_color_fld = os.path.join(octree_dir, "color_fld_16.bin")
    octree_color_comm = os.path.join(octree_dir, "color_comm_16.bin")
    has_db = os.path.exists(db_path)

    # coords_3d.bin 읽기 전용 mmap (개별 논문 좌표 즉시 조회 · 무경합 스레드 안전)
    coords_fd = os.open(coords_path, os.O_RDONLY)
    coords_mm = mmap.mmap(coords_fd, 0, access=mmap.ACCESS_READ)
    c_magic, n_stars, world_scale = struct.unpack_from("<IIf", coords_mm, 0)
    if c_magic != 0x43573344:
        coords_mm.close()
        os.close(coords_fd)
        raise SystemExit(f"Invalid coords_3d.bin magic: {hex(c_magic)}")
    inv_q = world_scale / 32767.0
    star_struct = struct.Struct("<hhhBBBBbB")

    def read_star_pos(idx):
        if idx is None or idx < 0 or idx >= n_stars:
            return None
        qx, qy, qz, fld, dom, cited_log, is_conn, comm, adelic_q = star_struct.unpack_from(
            coords_mm, 12 + idx * 12
        )
        return {
            "idx": int(idx),
            "x": round(qx * inv_q, 2),
            "y": round(qy * inv_q, 2),
            "z": round(qz * inv_q, 2),
            "fld": int(fld),
            "dom": int(dom),
            "cited_log": int(cited_log),
            "is_conn": int(is_conn),
            "comm": int(comm),
            "adelic_q": int(adelic_q),
        }

    # 스레드별 읽기 전용 SQLite 커넥션 (무경합 고속 조회)
    local_state = threading.local()

    def get_db():
        if not has_db:
            return None
        conn = getattr(local_state, "conn", None)
        if conn is None:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            local_state.conn = conn
        return conn

    def lookup_idx(oa_id_int):
        conn = get_db()
        if conn is None:
            return None
        row = conn.execute("SELECT idx FROM papers WHERE oa_id=?", (oa_id_int,)).fetchone()
        return int(row[0]) if row is not None else None

    def build_bridges_cache():
        # index.html과 동일한 bridgeScore 공식으로 상위 600개 경계 다리 논문을 기동 시 1회 캐싱
        t0 = time.monotonic()
        with open(nodes_path, "rb") as nf:
            nodes_raw = nf.read()
        _, n_nodes = struct.unpack_from("<II", nodes_raw, 0)
        limit = min(n_stars, n_nodes)
        conn_col = coords_mm[12 + 9 : 12 + limit * 12 : 12]
        ad_col = coords_mm[12 + 11 : 12 + limit * 12 : 12]

        # 단일 무상수·무포화 물리 불변량 Φ_log(u) = log1p(τ_u/τ_p50) · log10(1 + 인용수)
        # (coords_3d.bin의 adelic_q가 이미 log1p 정규화·무포화 [0..255]로 저장되어 있음)
        b_cands = []
        for i in range(limit):
            if not conn_col[i]:
                continue
            aq = ad_col[i]
            if aq == 0:
                continue
            cit = struct.unpack_from("<I", nodes_raw, 8 + i * 24 + 8)[0]
            if cit == 0:
                continue
            score = (aq / 255.0) * math.log10(cit + 1)
            b_cands.append((score, i, cit))
        b_cands.sort(key=lambda x: x[0], reverse=True)

        items = []
        seen = set()
        top_oids = []
        for score, idx, cit in b_cands:
            if idx in seen:
                continue
            seen.add(idx)
            oa_id = struct.unpack_from("<Q", nodes_raw, 8 + idx * 24)[0]
            pos = read_star_pos(idx)
            if pos is None:
                continue
            pos["id"] = f"W{oa_id}"
            pos["cited"] = int(cit)
            pos["score"] = round(score, 4)
            items.append(pos)
            if len(items) <= 30:
                top_oids.append(int(oa_id))
            if len(items) >= 600:
                break

        # 상위 30개 비콘의 제목·저자는 캐시 시점에 미리 채워 네트워크 왕복 절감
        if has_db and top_oids:
            tmp_conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            tmp_conn.row_factory = sqlite3.Row
            ph = ",".join("?" for _ in top_oids)
            tmap = {}
            for row in tmp_conn.execute(
                f"SELECT oa_id, title, authors FROM papers WHERE oa_id IN ({ph})", top_oids
            ):
                tmap[f"W{row['oa_id']}"] = (row["title"] or "", row["authors"] or "")
            tmp_conn.close()
            for it in items[:30]:
                hit = tmap.get(it["id"])
                if hit:
                    it["title"], it["authors"] = hit

        # 252개 세부 분과 3D 중심 좌표 + 개수 (줌인 라벨용, 연결 별 우선)
        sf_acc = {}
        sf_counts = {}
        xyz_struct = struct.Struct("<hhh")
        sf_struct = struct.Struct("<H")
        for i in range(limit):
            sfv = sf_struct.unpack_from(nodes_raw, 8 + i * 24 + 20)[0]
            if not sfv:
                continue
            sf_counts[sfv] = sf_counts.get(sfv, 0) + 1
            qx, qy, qz = xyz_struct.unpack_from(coords_mm, 12 + i * 12)
            px = qx * inv_q
            py = qy * inv_q
            pz = qz * inv_q
            a = sf_acc.get(sfv)
            if a is None:
                a = [0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0]
                sf_acc[sfv] = a
            a[4] += px
            a[5] += py
            a[6] += pz
            a[7] += 1
            if conn_col[i]:
                a[0] += px
                a[1] += py
                a[2] += pz
                a[3] += 1
        subfields_pos = {}
        for sfv, a in sf_acc.items():
            if a[3] > 0:
                subfields_pos[str(sfv)] = [
                    round(a[0] / a[3], 1),
                    round(a[1] / a[3], 1),
                    round(a[2] / a[3], 1),
                ]
            elif a[7] > 0:
                subfields_pos[str(sfv)] = [
                    round(a[4] / a[7], 1),
                    round(a[5] / a[7], 1),
                    round(a[6] / a[7], 1),
                ]

        payload = json.dumps(
            {
                "items": items,
                "subfields": subfields_pos,
                "sf_counts": {str(k): v for k, v in sf_counts.items()},
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        print(
            f"Bridges cache ready: {len(items)} items, {len(subfields_pos)} subfields in "
            f"{(time.monotonic() - t0) * 1000:.0f} ms",
            flush=True,
        )
        return payload

    bridges_cache_bytes = build_bridges_cache()

    def enrich_neighbors_from_db(payload, with_pos=False):
        conn = get_db()
        if conn is None or not payload or "self" not in payload:
            return payload
        s_node = payload["self"]
        ids = []
        if s_node.get("id", "").startswith("W"):
            ids.append(int(s_node["id"][1:]))
        for lst_key in ("direct", "cocite"):
            for item in payload.get(lst_key) or []:
                if item.get("id", "").startswith("W"):
                    ids.append(int(item["id"][1:]))
        if not ids:
            return payload

        uniq = list(set(ids))
        info_map = {}
        # SQLite 변수 한도(999) 안전 청크 조회
        for i in range(0, len(uniq), 500):
            chunk = uniq[i : i + 500]
            ph = ",".join("?" for _ in chunk)
            for row in conn.execute(
                f"SELECT idx, oa_id, title, authors, topic, layer FROM papers WHERE oa_id IN ({ph})",
                chunk,
            ):
                info_map[f"W{row['oa_id']}"] = (
                    int(row["idx"]),
                    row["title"],
                    row["authors"],
                    row["topic"] or "",
                    row["layer"] or "",
                )
        for node in [s_node] + (payload.get("direct") or []) + (payload.get("cocite") or []):
            hit = info_map.get(node.get("id"))
            if hit:
                n_idx, node["title"], node["authors"], node["topic"], node["layer"] = hit
                if with_pos:
                    pos = read_star_pos(n_idx)
                    if pos is not None:
                        node["idx"] = pos["idx"]
                        node["x"] = pos["x"]
                        node["y"] = pos["y"]
                        node["z"] = pos["z"]
                        node["comm"] = pos["comm"]
                        node["adelic_q"] = pos["adelic_q"]
                        node["is_conn"] = pos["is_conn"]
        return payload

    def run_neighbors_by_idx(self_idx, with_pos=False):
        if self_idx is None or self_idx < 0 or self_idx >= n_stars:
            return {}
        res = subprocess.run(
            [NEIGHBORS_BIN, nodes_path, adj_path, obs_path, str(self_idx)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return {}
        try:
            payload = json.loads(res.stdout)
        except Exception:
            return {}
        return enrich_neighbors_from_db(payload, with_pos=with_pos)

    def search_papers_fts(q_raw, limit=18):
        conn = get_db()
        if conn is None:
            return []
        q_clean = q_raw.strip()
        if not q_clean:
            return []
        # W123456 형태 직접 ID 검색 지원
        if re.fullmatch(r"W\d+", q_clean, re.IGNORECASE):
            oid = int(q_clean[1:])
            rows = conn.execute(
                "SELECT oa_id, title, authors, year, cited, fwci, dom, fld, sf FROM papers WHERE oa_id=?",
                (oid,),
            ).fetchall()
        else:
            tokens = [t for t in FTS_SAFE_RE.sub(" ", q_clean).split() if len(t) >= 2]
            if not tokens:
                return []
            fts_q = " ".join(f'"{t}"*' for t in tokens[:6])
            try:
                rows = conn.execute(
                    """
                    SELECT p.oa_id, p.title, p.authors, p.year, p.cited, p.fwci, p.dom, p.fld, p.sf
                    FROM papers_fts f
                    JOIN papers p ON p.oa_id = f.rowid
                    WHERE papers_fts MATCH ?
                    ORDER BY (COALESCE(p.fwci, 0) * 40.0 + COALESCE(p.cited, 0)) DESC
                    LIMIT ?
                    """,
                    (fts_q, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        return [
            [
                f"W{r['oa_id']}",
                r["title"],
                r["year"] or 0,
                r["cited"] or 0,
                round(r["fwci"] or 0.0, 1),
                str(r["dom"] or 0),
                str(r["fld"] or 0),
                str(r["sf"] or 0),
                r["authors"] or "",
            ]
            for r in rows
        ]

    class Cosmic3DHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send_bytes(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            cache = "no-cache" if ("json" in ctype or "octet" in ctype or "html" in ctype) else "max-age=60"
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                if not os.path.exists(INDEX_HTML):
                    self.send_bytes(404, b"index.html not found", "text/plain; charset=utf-8")
                    return
                with open(INDEX_HTML, "rb") as f:
                    self.send_bytes(200, f.read(), "text/html; charset=utf-8")
                return

            if path in ("/octree", "/octree_viewer.html"):
                # 중복 뷰어 제거: 단일 통합 뷰어의 스트리밍 모드(/?stream=1)로 302 리다이렉트
                self.send_response(302)
                self.send_header("Location", "/?stream=1")
                self.send_header("Content-Length", "0")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                return

            if path == "/api/octree/manifest":
                if not os.path.exists(octree_manifest):
                    self.send_bytes(404, b"{}", "application/json; charset=utf-8")
                    return
                with open(octree_manifest, "rb") as f:
                    self.send_bytes(200, f.read(), "application/json; charset=utf-8")
                return

            if path == "/api/octree/pack":
                if not os.path.exists(octree_pack):
                    self.send_bytes(404, b"", "text/plain")
                    return
                file_sz = os.path.getsize(octree_pack)
                rng = self.headers.get("Range", "")
                m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
                if m and (m.group(1) or m.group(2)):
                    start = int(m.group(1)) if m.group(1) else 0
                    end = int(m.group(2)) if m.group(2) else (file_sz - 1)
                    start = max(0, min(start, file_sz - 1))
                    end = max(start, min(end, file_sz - 1))
                    length = end - start + 1
                    with open(octree_pack, "rb") as f:
                        f.seek(start)
                        chunk = f.read(length)
                    self.send_response(206)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_sz}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                with open(octree_pack, "rb") as f:
                    self.send_bytes(200, f.read(), "application/octet-stream")
                return

            if path == "/api/meta":
                body = open(meta_path, "rb").read() if os.path.exists(meta_path) else b"{}"
                self.send_bytes(200, body, "application/json; charset=utf-8")
                return

            if path.startswith("/api/data/"):
                fname = path[len("/api/data/") :]
                ctype = ALLOWED_DATA.get(fname)
                if not ctype:
                    self.send_bytes(404, b"", "text/plain")
                    return
                fpath = os.path.join(data_dir, fname)
                if not os.path.exists(fpath):
                    self.send_bytes(404, b"", "text/plain")
                    return
                with open(fpath, "rb") as f:
                    self.send_bytes(200, f.read(), ctype)
                return

            if path == "/api/search":
                qs = parse_qs(parsed.query)
                q = (qs.get("q") or [""])[0]
                hits = search_papers_fts(q)
                self.send_bytes(
                    200,
                    json.dumps(hits, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return

            if path == "/api/topic_ids":
                qs = parse_qs(parsed.query)
                tp = ((qs.get("tp") or [""])[0]).strip()
                conn = get_db()
                ids = []
                if conn is not None and re.fullmatch(r"T\d+", tp, re.IGNORECASE):
                    tp_key = tp.upper()
                    ids = [
                        int(r[0])
                        for r in conn.execute("SELECT idx FROM papers WHERE topic=?", (tp_key,)).fetchall()
                    ]
                self.send_bytes(
                    200,
                    json.dumps(ids, separators=(",", ":")).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return

            if path == "/api/titles":
                qs = parse_qs(parsed.query)
                raw_ids = ((qs.get("ids") or [""])[0]).split(",")
                oids = []
                for s in raw_ids:
                    s = s.strip()
                    num = s[1:] if s.startswith("W") else s
                    if num.isdigit():
                        oids.append(int(num))
                    if len(oids) >= 40:
                        break
                out = {}
                conn = get_db()
                if conn is not None and oids:
                    ph = ",".join("?" for _ in oids)
                    for row in conn.execute(
                        f"SELECT oa_id, title, authors FROM papers WHERE oa_id IN ({ph})",
                        oids,
                    ):
                        out[f"W{row['oa_id']}"] = {
                            "title": row["title"] or "",
                            "authors": row["authors"] or "",
                        }
                self.send_bytes(
                    200,
                    json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return

            if path == "/api/titles_idx":
                qs = parse_qs(parsed.query)
                raw_ids = ((qs.get("ids") or [""])[0]).split(",")
                idxs = []
                for s in raw_ids:
                    s = s.strip()
                    if s.isdigit():
                        idxs.append(int(s))
                    if len(idxs) >= 40:
                        break
                out = {}
                conn = get_db()
                if conn is not None and idxs:
                    ph = ",".join("?" for _ in idxs)
                    for row in conn.execute(
                        f"SELECT idx, oa_id, title, authors, year, cited FROM papers WHERE idx IN ({ph})",
                        idxs,
                    ):
                        out[str(row["idx"])] = {
                            "oa_id": f"W{row['oa_id']}",
                            "title": row["title"] or "",
                            "authors": row["authors"] or "",
                            "year": int(row["year"] or 0),
                            "cited": int(row["cited"] or 0),
                        }
                self.send_bytes(
                    200,
                    json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return

            if path == "/api/octree/bridges":
                self.send_bytes(200, bridges_cache_bytes, "application/json; charset=utf-8")
                return

            if path == "/api/octree/color_vol":
                qs = parse_qs(parsed.query)
                mode = ((qs.get("mode") or ["fld"])[0]).strip().lower()
                cpath = octree_color_comm if mode == "comm" else octree_color_fld
                if not os.path.exists(cpath):
                    self.send_bytes(404, b"", "text/plain")
                    return
                with open(cpath, "rb") as f:
                    self.send_bytes(200, f.read(), "application/octet-stream")
                return

            if path == "/api/paper_pos":
                qs = parse_qs(parsed.query)
                # 다건 조회 (?ids=W1,W2,..., 최대 40개)
                if "ids" in qs:
                    raw_ids = ((qs.get("ids") or [""])[0]).split(",")
                    oids = []
                    for s in raw_ids:
                        s = s.strip()
                        num = s[1:] if s.startswith(("W", "w")) else s
                        if num.isdigit():
                            oids.append(int(num))
                        if len(oids) >= 40:
                            break
                    out = {}
                    conn = get_db()
                    if conn is not None and oids:
                        ph = ",".join("?" for _ in oids)
                        for row in conn.execute(
                            f"SELECT idx, oa_id FROM papers WHERE oa_id IN ({ph})", oids
                        ):
                            pos = read_star_pos(int(row["idx"]))
                            if pos is not None:
                                wid = f"W{row['oa_id']}"
                                pos["id"] = wid
                                out[wid] = pos
                    self.send_bytes(
                        200,
                        json.dumps({"items": out}, separators=(",", ":")).encode("utf-8"),
                        "application/json; charset=utf-8",
                    )
                    return

                # 단건 조회 (?idx=<n> 또는 ?id=W..., ?meta=1 시 제목·저자·연도·인용 포함)
                raw_idx = ((qs.get("idx") or [""])[0]).strip()
                wid = ((qs.get("id") or [""])[0]).strip()
                want_meta = ((qs.get("meta") or [""])[0]).strip() == "1"
                target_idx = None
                out_wid = ""
                meta_row = None
                conn = get_db()
                if raw_idx.isdigit():
                    target_idx = int(raw_idx)
                    if conn is not None:
                        cols = (
                            "oa_id, title, authors, year, cited, fwci"
                            if want_meta
                            else "oa_id"
                        )
                        meta_row = conn.execute(
                            f"SELECT {cols} FROM papers WHERE idx=?", (target_idx,)
                        ).fetchone()
                        if meta_row is not None:
                            out_wid = f"W{meta_row['oa_id']}"
                else:
                    num = wid[1:] if wid.startswith(("W", "w")) else wid
                    if num.isdigit():
                        out_wid = f"W{int(num)}"
                        if conn is not None and want_meta:
                            meta_row = conn.execute(
                                "SELECT idx, oa_id, title, authors, year, cited, fwci "
                                "FROM papers WHERE oa_id=?",
                                (int(num),),
                            ).fetchone()
                            if meta_row is not None:
                                target_idx = int(meta_row["idx"])
                        else:
                            target_idx = lookup_idx(int(num))
                pos = read_star_pos(target_idx)
                if pos is None:
                    self.send_bytes(200, b"{}", "application/json; charset=utf-8")
                    return
                if out_wid:
                    pos["id"] = out_wid
                if want_meta and meta_row is not None:
                    pos["title"] = meta_row["title"] or ""
                    pos["authors"] = meta_row["authors"] or ""
                    pos["year"] = meta_row["year"] or 0
                    pos["cited"] = meta_row["cited"] or 0
                    pos["fwci"] = round(meta_row["fwci"] or 0.0, 1)
                self.send_bytes(
                    200,
                    json.dumps(pos, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return

            if path == "/api/neighbors_idx":
                qs = parse_qs(parsed.query)
                raw_idx = ((qs.get("idx") or [""])[0]).strip()
                if not raw_idx.isdigit():
                    self.send_bytes(200, b"{}", "application/json; charset=utf-8")
                    return
                payload = run_neighbors_by_idx(int(raw_idx), with_pos=True)
                self.send_bytes(
                    200,
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return

            if path == "/api/neighbors":
                qs = parse_qs(parsed.query)
                wid = ((qs.get("id") or [""])[0]).strip()
                num = wid[1:] if wid.startswith("W") else wid
                if not num.isdigit():
                    self.send_bytes(200, b"{}", "application/json; charset=utf-8")
                    return
                self_idx = lookup_idx(int(num))
                if self_idx is None:
                    self.send_bytes(200, b"{}", "application/json; charset=utf-8")
                    return
                payload = run_neighbors_by_idx(self_idx, with_pos=False)
                self.send_bytes(
                    200,
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return

            self.send_bytes(404, b"Not Found", "text/plain; charset=utf-8")

    return Cosmic3DHandler


class FastHTTPServer(ThreadingHTTPServer):
    # Promise.all 병렬 6개+ 요청 시 macOS 기본 listen(5) 백로그 초과로 인한 ECONNRESET 방지
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64


def main():
    ap = argparse.ArgumentParser(description="ArithField 3D viewer and octree streaming server")
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--port", type=int, default=8768)
    args = ap.parse_args()

    for req in ("coords_3d.bin", "nodes.bin", "adj.bin", "edges_3d.bin", "density_3d.bin"):
        p = os.path.join(args.data, req)
        if not os.path.exists(p):
            raise SystemExit(f"Required 3D data file missing: {p}")
    if not os.path.exists(NEIGHBORS_BIN):
        raise SystemExit(f"neighbors_3d binary missing: {NEIGHBORS_BIN}")

    server = FastHTTPServer(("127.0.0.1", args.port), make_handler(args.data))
    print(f"ArithField standalone server running at http://127.0.0.1:{args.port}/ (data={args.data})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
