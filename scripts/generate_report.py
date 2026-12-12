#!/usr/bin/env python3
"""Kiểm định thư mục report/checkpoint/ và tự động sinh report/README.md cho CI."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = REPO_ROOT / "report"
CHECKPOINT_DIR = REPORT_DIR / "checkpoint"
README_PATH = REPORT_DIR / "README.md"
MAX_TRAINING_SECONDS = 3602.0

VERSION_RE = re.compile(r"^v?(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:[_-](.*))?$", re.IGNORECASE)


@dataclass(frozen=True)
class CheckpointEntry:
    """Thông tin tổng hợp của một phiên bản checkpoint thuộc một phân loại thuật toán."""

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


@dataclass(frozen=True)
class CategoryReport:
    """Bảng xếp hạng đầy đủ các phiên bản của một phân loại thuật toán."""

    algo_dir: str
    display_name: str
    family: str
    best: CheckpointEntry
    ranked_versions: list[CheckpointEntry]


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


def build_checkpoint_entry(
    algo_dir: Path,
    version_dir: Path,
    data: dict,
    json_path: Path,
) -> CheckpointEntry:
    """Tạo CheckpointEntry từ dữ liệu JSON và tài nguyên đi kèm của một phiên bản."""
    pngs = sorted(version_dir.glob("*.png"))
    log_file = version_dir / "run_log.md"
    rows = data["rows"]
    return CheckpointEntry(
        algo_dir=algo_dir.name,
        algorithm=str(data.get("algorithm") or algo_dir.name).upper(),
        family=str(data.get("family") or "unknown"),
        version=version_dir.name,
        spec_version=str(data.get("spec_version") or "—"),
        training_seconds=float(data["training_seconds"]),
        json_rel=json_path.relative_to(REPORT_DIR).as_posix(),
        curves_rel=pngs[0].relative_to(REPORT_DIR).as_posix() if pngs else None,
        log_rel=log_file.relative_to(REPORT_DIR).as_posix() if log_file.is_file() else None,
        hard_base=find_row(rows, "hard_to_hard", "base_policy"),
        transfer_base=find_row(rows, "easy_to_hard", "base_policy"),
        easy_base=find_row(rows, "easy_to_easy", "base_policy"),
    )


def sort_entries_by_performance(entries: list[CheckpointEntry]) -> list[CheckpointEntry]:
    """Sắp xếp danh sách checkpoint từ cao xuống thấp theo hiệu năng đối đầu base_policy."""
    # Sắp xếp phụ theo phiên bản giảm dần và tên phân loại tăng dần trước khi sort ổn định theo điểm.
    ordered = sorted(entries, key=lambda e: parse_version_key(e.version), reverse=True)
    ordered.sort(key=lambda e: e.algo_dir.lower())
    ordered.sort(
        key=lambda e: (
            -win_sort_value(e.hard_base),
            -kd_sort_value(e.hard_base),
            -win_sort_value(e.transfer_base),
            -kd_sort_value(e.transfer_base),
            -win_sort_value(e.easy_base),
            -kd_sort_value(e.easy_base),
        )
    )
    return ordered


def format_resources(entry: CheckpointEntry) -> str:
    """Định dạng danh sách liên kết tài nguyên (JSON, Curves, Log) của một phiên bản."""
    resources = [f"[JSON](./{entry.json_rel})"]
    if entry.curves_rel:
        resources.append(f"[Curves](./{entry.curves_rel})")
    if entry.log_rel:
        resources.append(f"[Log](./{entry.log_rel})")
    return " · ".join(resources)


def format_variant_spec(entry: CheckpointEntry) -> str:
    """Định dạng tên thuật toán/biến thể và spec_version cho bảng chi tiết từng phân loại."""
    algo_tag = f"`{entry.algorithm.lower()}`"
    if entry.spec_version != "—":
        return f"{algo_tag} · `{entry.spec_version}`"
    return algo_tag


def collect_category_reports() -> list[CategoryReport]:
    """Kiểm định toàn bộ report/checkpoint/ và tổng hợp bảng xếp hạng cho từng phân loại."""
    if not CHECKPOINT_DIR.is_dir():
        raise ValueError(f"[MISSING DIR] Không tìm thấy thư mục: {CHECKPOINT_DIR}")

    pt_files = sorted(CHECKPOINT_DIR.rglob("*.pt"))
    if pt_files:
        rels = ", ".join(p.relative_to(REPO_ROOT).as_posix() for p in pt_files)
        raise ValueError(f"[FORBIDDEN PT] Không được lưu file *.pt trong report/checkpoint/: {rels}")

    algo_dirs = sorted(p for p in CHECKPOINT_DIR.iterdir() if p.is_dir())
    if not algo_dirs:
        raise ValueError("[EMPTY CHECKPOINT] Không có thư mục thuật toán nào trong report/checkpoint/.")

    categories: list[CategoryReport] = []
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
        version_entries: list[CheckpointEntry] = []
        for v_dir in version_dirs:
            json_path = find_single_results_json(v_dir)
            data = validate_and_load_json(json_path)
            version_entries.append(build_checkpoint_entry(algo_dir, v_dir, data, json_path))

        ranked_versions = sort_entries_by_performance(version_entries)
        best = ranked_versions[0]
        categories.append(
            CategoryReport(
                algo_dir=algo_dir.name,
                display_name=algo_dir.name.upper(),
                family=best.family,
                best=best,
                ranked_versions=ranked_versions,
            )
        )

    best_order = {
        entry.algo_dir: idx
        for idx, entry in enumerate(sort_entries_by_performance([c.best for c in categories]))
    }
    categories.sort(key=lambda c: best_order[c.algo_dir])
    return categories


def render_readme(categories: list[CategoryReport]) -> str:
    """Kết xuất nội dung Markdown cho report/README.md."""
    lines = [
        "# Báo cáo Tổng hợp Checkpoint & Bảng Xếp hạng Thuật toán",
        "",
        "> **Tệp được tạo tự động bởi CI** thông qua [`scripts/generate_report.py`](../scripts/generate_report.py). "
        "Không chỉnh sửa trực tiếp tệp này; xem quy ước cập nhật tại [`report/ai-guides.md`](./ai-guides.md).",
        "",
        "## Leaderboard Toàn bộ Phân loại Thuật toán (Đại diện Version Tốt nhất)",
        "",
        "> Lấy phiên bản có thành tích cao nhất làm đại diện cho mỗi phân loại trong `report/checkpoint/` "
        "(đối đầu `base_policy`, ưu tiên `hard_to_hard` → `easy_to_hard` → `easy_to_easy` ↓).",
        "",
        "| Hạng | Phân loại | Họ | Version tốt nhất | `hard_to_hard` (vs Base) | `easy_to_hard` (vs Base) | `easy_to_easy` (vs Base) | Train (phút) | Tài nguyên |",
        "| :---: | :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- |",
    ]

    for rank, cat in enumerate(categories, start=1):
        best = cat.best
        version_link = f"[`{best.version}`](./checkpoint/{best.algo_dir}/{best.version}/)"
        if best.algorithm.lower() != cat.algo_dir.lower():
            version_link = f"{version_link} (`{best.algorithm.lower()}`)"

        lines.append(
            f"| {rank} | **{cat.display_name}** | `{cat.family}` | {version_link} "
            f"| {format_cell(best.hard_base)} | {format_cell(best.transfer_base)} "
            f"| {format_cell(best.easy_base)} "
            f"| {best.training_seconds / 60:.1f} | {format_resources(best)} |"
        )

    for cat in categories:
        lines.extend(
            [
                "",
                f"## Bảng Xếp hạng {cat.display_name} (`{cat.family}` — {len(cat.ranked_versions)} phiên bản)",
                "",
                "| Hạng | Version | Biến thể / Spec | `hard_to_hard` (vs Base) | `easy_to_hard` (vs Base) | `easy_to_easy` (vs Base) | Train (phút) | Tài nguyên |",
                "| :---: | :--- | :--- | :--- | :--- | :--- | ---: | :--- |",
            ]
        )
        for rank, entry in enumerate(cat.ranked_versions, start=1):
            version_link = f"[`{entry.version}`](./checkpoint/{entry.algo_dir}/{entry.version}/)"
            lines.append(
                f"| {rank} | {version_link} | {format_variant_spec(entry)} "
                f"| {format_cell(entry.hard_base)} | {format_cell(entry.transfer_base)} "
                f"| {format_cell(entry.easy_base)} "
                f"| {entry.training_seconds / 60:.1f} | {format_resources(entry)} |"
            )

    lines.extend(
        [
            "",
            "## Quy tắc Xếp hạng & Kiểm định",
            "",
            "- **Thứ tự sắp xếp:** Giảm dần theo Win Rate đối đầu `base_policy` theo thứ tự ưu tiên: `hard_to_hard` → `easy_to_hard` → `easy_to_easy` (nếu bằng Win Rate ở cùng mức ưu tiên sẽ xét tiếp `K/D` giảm dần; nếu vẫn bằng nhau ưu tiên phiên bản cao hơn).",
            "- **Đại diện Leaderboard:** Với mỗi thư mục phân loại `report/checkpoint/<algorithm>/`, tự động chọn phiên bản xếp hạng cao nhất theo quy tắc trên.",
            "- **Bảng xếp hạng từng phân loại:** Mỗi phân loại thuật toán có một mục riêng liệt kê toàn bộ các phiên bản theo thứ tự từ cao xuống thấp.",
            "- **Kiểm tra local trước khi push:**",
            "",
            "```bash",
            "python scripts/generate_report.py --check",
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
        categories = collect_category_reports()
    except ValueError as err:
        print(err, file=sys.stderr)
        return 1

    total_versions = sum(len(cat.ranked_versions) for cat in categories)
    expected = render_readme(categories)

    if args.check:
        if not README_PATH.is_file():
            print("[OUT OF SYNC] Chưa tồn tại report/README.md. Hãy chạy script không có --check.", file=sys.stderr)
            return 1
        current = README_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
        if current != expected:
            print(
                "[OUT OF SYNC] report/README.md không khớp với dữ liệu trong report/checkpoint/. "
                "Hãy chạy: python scripts/generate_report.py",
                file=sys.stderr,
            )
            return 1
        print(f"[PASS] report/README.md đã đồng bộ ({len(categories)} phân loại, {total_versions} phiên bản).")
        return 0

    README_PATH.write_text(expected, encoding="utf-8", newline="\n")
    print(
        f"[UPDATED] Đã sinh {README_PATH.relative_to(REPO_ROOT).as_posix()} "
        f"({len(categories)} phân loại, {total_versions} phiên bản)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
