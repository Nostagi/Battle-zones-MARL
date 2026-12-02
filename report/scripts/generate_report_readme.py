#!/usr/bin/env python3
"""Kiểm định thư mục report/checkpoint/ và tự động sinh report/README.md cho CI."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REPORT_DIR = REPO_ROOT / "report"
CHECKPOINT_DIR = REPORT_DIR / "checkpoint"
README_PATH = REPORT_DIR / "README.md"
MAX_TRAINING_SECONDS = 3602.0

VERSION_RE = re.compile(r"^v?(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:[_-](.*))?$", re.IGNORECASE)


@dataclass(frozen=True)
class CheckpointEntry:
    """Thông tin tổng hợp của một phiên bản thuật toán mới nhất."""

    algo_dir: str
    algorithm: str
    family: str
    version: str
    spec_version: str
    training_seconds: float
    json_rel: str
    curves_rel: str | None
    log_rel: str | None
    hard_base: dict | None
    transfer_base: dict | None
    easy_base: dict | None


def parse_version_key(version_name: str) -> tuple[int, int, int, int, str, str]:
    """Tạo khóa sắp xếp tất định từ tên thư mục phiên bản."""
    match = VERSION_RE.match(version_name.strip())
    if not match:
        return (0, 0, 0, 0, "", version_name.lower())
    major = int(match.group(1))
    minor = int(match.group(2) or 0)
    patch = int(match.group(3) or 0)
    suffix = (match.group(4) or "").lower()
    return (1, major, minor, patch, suffix, version_name.lower())


def find_single_results_json(version_dir: Path) -> Path:
    """Tìm và kiểm tra duy nhất 1 tệp *_results_A.json (hoặc results_A.json)."""
    candidates = sorted(version_dir.glob("*_results_A.json"))
    fallback = version_dir / "results_A.json"
    if not candidates and fallback.is_file():
        candidates = [fallback]
    if len(candidates) != 1:
        rel = version_dir.relative_to(REPO_ROOT).as_posix()
        raise ValueError(
            f"[INVALID CHECKPOINT] {rel}: Cần đúng 1 tệp *_results_A.json "
            f"(tìm thấy {len(candidates)})."
        )
    return candidates[0]


def validate_and_load_json(json_path: Path) -> dict:
    """Đọc và kiểm định schema tối thiểu của tệp kết quả JSON."""
    rel = json_path.relative_to(REPO_ROOT).as_posix()
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"[INVALID JSON] {rel}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"[INVALID SCHEMA] {rel}: Root JSON phải là object.")
    if not isinstance(data.get("rows"), list):
        raise ValueError(f"[INVALID SCHEMA] {rel}: Thiếu trường 'rows' dạng list.")

    train_sec = data.get("training_seconds")
    if not isinstance(train_sec, (int, float)):
        raise ValueError(f"[INVALID SCHEMA] {rel}: Thiếu 'training_seconds' dạng số.")
    if float(train_sec) > MAX_TRAINING_SECONDS:
        raise ValueError(
            f"[BUDGET EXCEEDED] {rel}: training_seconds={train_sec} > {MAX_TRAINING_SECONDS}."
        )
    return data


def find_row(rows: list[dict], experiment: str, opponent: str) -> dict | None:
    """Tìm dòng kết quả theo tên kịch bản và đối thủ."""
    for row in rows:
        if row.get("experiment") == experiment and row.get("opponent") == opponent:
            return row
    return None


def win_sort_value(row: dict | None) -> float:
    """Trả về win rate để sắp xếp; chưa đánh giá sẽ xếp cuối."""
    if not row or row.get("status") != "evaluated":
        return -1.0
    win = row.get("metrics", {}).get("win")
    return float(win) if isinstance(win, (int, float)) else -1.0


def kd_sort_value(row: dict | None) -> float:
    """Trả về K/D để phân định khi win rate bằng nhau."""
    if not row or row.get("status") != "evaluated":
        return -1.0
    kd = row.get("metrics", {}).get("kd_ratio")
    return float(kd) if isinstance(kd, (int, float)) else -1.0


def format_cell(row: dict | None) -> str:
    """Định dạng ngắn gọn win rate và K/D cho một ô trong bảng Markdown."""
    if not row:
        return "—"
    if row.get("status") != "evaluated":
        return f"`{row.get('status', 'pending')}`"
    metrics = row.get("metrics", {})
    win = metrics.get("win")
    kd = metrics.get("kd_ratio")
    if not isinstance(win, (int, float)):
        return "—"
    win_str = f"**{win * 100:.1f}%**"
    if isinstance(kd, (int, float)):
        kd_str = f"{kd:.0f}" if kd >= 100 else f"{kd:.2f}"
        return f"{win_str} (K/D {kd_str})"
    return win_str


def collect_latest_checkpoints() -> list[CheckpointEntry]:
    """Kiểm định toàn bộ report/checkpoint/ và lấy version mới nhất của mỗi thuật toán."""
    if not CHECKPOINT_DIR.is_dir():
        raise ValueError(f"[MISSING DIR] Không tìm thấy thư mục: {CHECKPOINT_DIR}")

    pt_files = sorted(CHECKPOINT_DIR.rglob("*.pt"))
    if pt_files:
        rels = ", ".join(p.relative_to(REPO_ROOT).as_posix() for p in pt_files)
        raise ValueError(f"[FORBIDDEN PT] Không được lưu file *.pt trong report/checkpoint/: {rels}")

    algo_dirs = sorted(p for p in CHECKPOINT_DIR.iterdir() if p.is_dir())
    if not algo_dirs:
        raise ValueError("[EMPTY CHECKPOINT] Không có thư mục thuật toán nào trong report/checkpoint/.")

    entries: list[CheckpointEntry] = []
    for algo_dir in algo_dirs:
        version_dirs = sorted(
            (p for p in algo_dir.iterdir() if p.is_dir()),
            key=lambda p: parse_version_key(p.name),
        )
        if not version_dirs:
            raise ValueError(
                f"[MISSING VERSION] {algo_dir.relative_to(REPO_ROOT).as_posix()}: "
                "Chưa có thư mục phiên bản nào."
            )

        # Kiểm định mọi phiên bản để CI bắt lỗi ngay cả trên các bản lưu trước đó.
        parsed_versions: list[tuple[Path, dict, Path]] = []
        for v_dir in version_dirs:
            json_path = find_single_results_json(v_dir)
            data = validate_and_load_json(json_path)
            parsed_versions.append((v_dir, data, json_path))

        latest_dir, latest_data, latest_json = parsed_versions[-1]
        pngs = sorted(latest_dir.glob("*.png"))
        log_file = latest_dir / "run_log.md"
        rows = latest_data["rows"]

        entries.append(
            CheckpointEntry(
                algo_dir=algo_dir.name,
                algorithm=str(latest_data.get("algorithm") or algo_dir.name).upper(),
                family=str(latest_data.get("family") or "unknown"),
                version=latest_dir.name,
                spec_version=str(latest_data.get("spec_version") or "—"),
                training_seconds=float(latest_data["training_seconds"]),
                json_rel=latest_json.relative_to(REPORT_DIR).as_posix(),
                curves_rel=pngs[0].relative_to(REPORT_DIR).as_posix() if pngs else None,
                log_rel=log_file.relative_to(REPORT_DIR).as_posix() if log_file.is_file() else None,
                hard_base=find_row(rows, "hard_to_hard", "base_policy"),
                transfer_base=find_row(rows, "easy_to_hard", "base_policy"),
                easy_base=find_row(rows, "easy_to_easy", "base_policy"),
            )
        )

    entries.sort(
        key=lambda e: (
            -win_sort_value(e.hard_base),
            -kd_sort_value(e.hard_base),
            -win_sort_value(e.transfer_base),
            -kd_sort_value(e.transfer_base),
            -win_sort_value(e.easy_base),
            -kd_sort_value(e.easy_base),
            e.algorithm,
        )
    )
    return entries


def render_readme(entries: list[CheckpointEntry]) -> str:
    """Kết xuất nội dung Markdown cho report/README.md."""
    lines = [
        "# Báo cáo Tổng hợp Checkpoint & Bảng Xếp hạng Thuật toán",
        "",
        "> **Tệp được tạo tự động bởi CI** thông qua [`report/scripts/generate_report_readme.py`](./scripts/generate_report_readme.py). "
        "Không chỉnh sửa trực tiếp tệp này; xem quy ước cập nhật tại [`report/ai-guides.md`](./ai-guides.md).",
        "",
        "## Bảng Xếp hạng Phiên bản Mới nhất (Đối đầu `base_policy`, ưu tiên `hard_to_hard` → `easy_to_hard` → `easy_to_easy` ↓)",
        "",
        "| Hạng | Thuật toán | Họ | Version mới nhất | `hard_to_hard` (vs Base) | `easy_to_hard` (vs Base) | `easy_to_easy` (vs Base) | Train (phút) | Tài nguyên |",
        "| :---: | :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- |",
    ]

    for rank, entry in enumerate(entries, start=1):
        version_link = f"[`{entry.version}`](./checkpoint/{entry.algo_dir}/{entry.version}/)"
        resources = [f"[JSON](./{entry.json_rel})"]
        if entry.curves_rel:
            resources.append(f"[Curves](./{entry.curves_rel})")
        if entry.log_rel:
            resources.append(f"[Log](./{entry.log_rel})")
        res_str = " · ".join(resources)

        lines.append(
            f"| {rank} | **{entry.algorithm}** | `{entry.family}` | {version_link} "
            f"| {format_cell(entry.hard_base)} | {format_cell(entry.transfer_base)} "
            f"| {format_cell(entry.easy_base)} "
            f"| {entry.training_seconds / 60:.1f} | {res_str} |"
        )

    lines.extend(
        [
            "",
            "## Quy tắc Xếp hạng & Kiểm định",
            "",
            "- **Thứ tự sắp xếp:** Giảm dần theo Win Rate đối đầu `base_policy` theo thứ tự ưu tiên: `hard_to_hard` → `easy_to_hard` → `easy_to_easy` (nếu bằng Win Rate ở cùng mức ưu tiên sẽ xét tiếp `K/D` giảm dần).",
            "- **Chọn phiên bản mới nhất:** Tự động chọn thư mục có số phiên bản cao nhất trong `report/checkpoint/<algorithm>/<version>/`.",
            "- **Kiểm tra local trước khi push:**",
            "",
            "```bash",
            "python report/scripts/generate_report_readme.py --check",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kiểm định checkpoint và sinh report/README.md.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Chỉ kiểm tra report/README.md hiện tại có khớp với dữ liệu checkpoint hay không.",
    )
    args = parser.parse_args(argv)

    try:
        entries = collect_latest_checkpoints()
    except ValueError as err:
        print(err, file=sys.stderr)
        return 1

    expected = render_readme(entries)

    if args.check:
        if not README_PATH.is_file():
            print("[OUT OF SYNC] Chưa tồn tại report/README.md. Hãy chạy script không có --check.", file=sys.stderr)
            return 1
        current = README_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
        if current != expected:
            print(
                "[OUT OF SYNC] report/README.md không khớp với dữ liệu trong report/checkpoint/. "
                "Hãy chạy: python report/scripts/generate_report_readme.py",
                file=sys.stderr,
            )
            return 1
        print(f"[PASS] report/README.md đã đồng bộ ({len(entries)} thuật toán).")
        return 0

    README_PATH.write_text(expected, encoding="utf-8", newline="\n")
    print(f"[UPDATED] Đã sinh {README_PATH.relative_to(REPO_ROOT).as_posix()} ({len(entries)} thuật toán).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
