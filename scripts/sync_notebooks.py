#!/usr/bin/env python3
"""Đồng bộ mã nguồn từ thư mục `src/` vào mục `## 5` và `## 6` của các notebook (hỗ trợ `--check` cho CI).

Cấu hình nằm tập trung tại `NOTEBOOK_CONFIGS` ngay đầu tệp: mỗi phần tử là một dict
mô tả `notebook` đích và danh sách `modules` cần ghi đè theo từng mục Markdown.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

# ==============================================================================
# CẤU HÌNH ĐỒNG BỘ NOTEBOOK (thêm dict vào danh sách này cho QMIX, VDN, ...)
# ==============================================================================
NOTEBOOK_CONFIGS: list[dict[str, Any]] = [
    {
        "notebook": "notebooks/Policy-based/mappo.ipynb",
        "modules": [
            {"section": "## 5.", "header": "## 5.", "sources": "src/algorithms/mappo/net.py"},
            {
                "section": "## 6.",
                "header": "### A.",
                "sources": [
                    {"path": "src/common/reward_shaper.py", "include_defs": ["RewardShaperConfig"]},
                    "src/algorithms/mappo/config.py",
                ],
            },
            {"section": "## 6.", "header": "### B.", "sources": "src/common/pfsp_pool.py"},
            {"section": "## 6.", "header": "### C.", "sources": ["src/common/buffers/base.py", "src/common/buffers/rollout_buffer.py"]},
            {"section": "## 6.", "header": "### D.", "sources": "src/algorithms/mappo/trainer.py"},
            {
                "section": "## 6.",
                "header": "### E.",
                "sources": [{"path": "src/common/reward_shaper.py", "exclude_defs": ["RewardShaperConfig"]}],
            },
            {"section": "## 6.", "header": "### F.", "sources": ["src/common/custom_utils.py", "src/common/multi_env.py"]},
            {"section": "## 6.", "header": "### G.", "sources": "src/algorithms/mappo/train_loop.py"},
        ],
    },
    {
        "notebook": "notebooks/Policy-based/matrpo.ipynb",
        "modules": [
            {"section": "## 5.", "header": "## 5.", "sources": "src/algorithms/matrpo/net.py"},
            {
                "section": "## 6.",
                "header": "### A.",
                "sources": [
                    {"path": "src/common/reward_shaper.py", "include_defs": ["RewardShaperConfig"]},
                    "src/algorithms/matrpo/config.py",
                ],
            },
            {"section": "## 6.", "header": "### B.", "sources": "src/common/pfsp_pool.py"},
            {"section": "## 6.", "header": "### C.", "sources": ["src/common/buffers/base.py", "src/common/buffers/rollout_buffer.py"]},
            {"section": "## 6.", "header": "### D.", "sources": "src/algorithms/matrpo/trainer.py"},
            {
                "section": "## 6.",
                "header": "### E.",
                "sources": [{"path": "src/common/reward_shaper.py", "exclude_defs": ["RewardShaperConfig"]}],
            },
            {"section": "## 6.", "header": "### F.", "sources": ["src/common/custom_utils.py", "src/common/multi_env.py"]},
            {"section": "## 6.", "header": "### G.", "sources": "src/algorithms/matrpo/train_loop.py"},
        ],
    },
    {
        "notebook": "notebooks/Policy-based/masac.ipynb",
        "modules": [
            {"section": "## 5.", "header": "## 5.", "sources": "src/algorithms/masac/net.py"},
            {
                "section": "## 6.",
                "header": "### A.",
                "sources": [
                    {"path": "src/common/reward_shaper.py", "include_defs": ["RewardShaperConfig"]},
                    "src/algorithms/masac/config.py",
                ],
            },
            {"section": "## 6.", "header": "### B.", "sources": "src/common/pfsp_pool.py"},
            {
                "section": "## 6.",
                "header": "### C.",
                "sources": [
                    "src/common/buffers/base.py",
                    {"path": "src/common/buffers/replay_buffer.py", "include_defs": ["DualStateReplayBuffer"]},
                ],
            },
            {"section": "## 6.", "header": "### D.", "sources": "src/algorithms/masac/trainer.py"},
            {
                "section": "## 6.",
                "header": "### E.",
                "sources": [{"path": "src/common/reward_shaper.py", "exclude_defs": ["RewardShaperConfig"]}],
            },
            {"section": "## 6.", "header": "### F.", "sources": ["src/common/custom_utils.py", "src/common/multi_env.py"]},
            {"section": "## 6.", "header": "### G.", "sources": "src/algorithms/masac/train_loop.py"},
        ],
    },
    {
        "notebook": "notebooks/Value-based/qmix/qmix.v8.ipynb",
        "modules": [
            {"section": "## 5.", "header": "## 5.", "sources": "src/algorithms/qmix/net.py"},
            {"section": "## 6.", "header": "### A.", "sources": "src/algorithms/qmix/config.py"},
            {"section": "## 6.", "header": "### B.", "sources": [{"path": "src/common/buffers/replay_buffer.py", "include_defs": ["NStepGPUReplayBuffer", "NStepAccumulator"]}]},
            {
                "section": "## 6.",
                "header": "### C.",
                "sources": [{"path": "src/algorithms/qmix/train_loop.py", "exclude_defs": ["_pick_ema_or_online", "train_one_setting"]}],
            },
            {"section": "## 6.", "header": "### D.", "sources": "src/algorithms/qmix/trainer.py"},
            {
                "section": "## 6.",
                "header": "### E.",
                "sources": [{"path": "src/algorithms/qmix/train_loop.py", "include_defs": ["_pick_ema_or_online", "train_one_setting"]}],
            },
        ],
    },
    {
        "notebook": "notebooks/Value-based/pqn_qmix.v1.ipynb",
        "modules": [
            {"section": "## 5.", "header": "## 5.", "sources": "src/algorithms/pqn_qmix/net.py"},
            {"section": "## 6.", "header": "### A.", "sources": "src/algorithms/pqn_qmix/config.py"},
            {"section": "## 6.", "header": "### B.", "sources": "src/algorithms/pqn_qmix/rollout.py"},
            {
                "section": "## 6.",
                "header": "### C.",
                "sources": [{"path": "src/algorithms/pqn_qmix/train_loop.py", "exclude_defs": ["_pick_ema_or_online", "train_one_setting"]}],
            },
            {"section": "## 6.", "header": "### D.", "sources": "src/algorithms/pqn_qmix/trainer.py"},
            {
                "section": "## 6.",
                "header": "### E.",
                "sources": [{"path": "src/algorithms/pqn_qmix/train_loop.py", "include_defs": ["_pick_ema_or_online", "train_one_setting"]}],
            },
        ],
    },
    {
        "notebook": "notebooks/Value-based/qplex/qplex.v4.ipynb",
        "modules": [
            {"section": "## 5.", "header": "## 5.", "sources": "src/algorithms/qplex/net.py"},
            {"section": "## 6.", "header": "### A.", "sources": "src/algorithms/qplex/config.py"},
            {"section": "## 6.", "header": "### B.", "sources": [{"path": "src/common/buffers/replay_buffer.py", "include_defs": ["NStepGPUReplayBuffer", "NStepAccumulator"]}]},
            {
                "section": "## 6.",
                "header": "### C.",
                "sources": [{"path": "src/algorithms/qplex/train_loop.py", "exclude_defs": ["_select_league_champion", "train_one_setting"]}],
            },
            {"section": "## 6.", "header": "### D.", "sources": "src/algorithms/qplex/trainer.py"},
            {
                "section": "## 6.",
                "header": "### E.",
                "sources": [{"path": "src/algorithms/qplex/train_loop.py", "include_defs": ["_select_league_champion", "train_one_setting"]}],
            },
        ],
    },
]

# Các ký hiệu & import đã có sẵn từ ## 1 -> ## 4 của khung notebook chuẩn.
DEFAULT_PREEXISTING_SYMBOLS: set[str] = {
    "os",
    "sys",
    "shutil",
    "subprocess",
    "Path",
    "json",
    "time",
    "math",
    "random",
    "warnings",
    "np",
    "torch",
    "nn",
    "F",
    "plt",
    "Image",
    "display",
    "bz",
    "DEVICE",
    "OUT_DIR",
    "seed_everything",
    "Policy",
    "RandomPolicy",
    "TorchPolicy",
    "load_policy",
    "team_names",
    "stack_obs",
}


INTERNAL_MODULE_ROOTS: tuple[str, ...] = ("src", "common", "algorithms")


def _is_internal_module(module_name: str | None) -> bool:
    """Kiểm tra module có thuộc mã nguồn nội bộ (`src/`, `common/`, `algorithms/`) không."""
    if not module_name:
        return False
    return module_name.split(".", 1)[0] in INTERNAL_MODULE_ROOTS


def _normalize_sources(raw_sources: str | dict[str, Any] | list[str | dict[str, Any]]) -> list[dict[str, Any]]:
    """Chuẩn hóa trường `sources` về danh sách dict `{path, include_defs, exclude_defs, strip_bases}`."""
    items = [raw_sources] if isinstance(raw_sources, (str, dict)) else list(raw_sources)
    normalized: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, str):
            normalized.append({"path": item, "include_defs": None, "exclude_defs": set(), "strip_bases": set()})
        else:
            inc = item.get("include_defs")
            normalized.append(
                {
                    "path": item["path"],
                    "include_defs": set(inc) if inc is not None else None,
                    "exclude_defs": set(item.get("exclude_defs", ())),
                    "strip_bases": set(item.get("strip_bases", ())),
                }
            )
    return normalized


def _collect_used_names(nodes: list[ast.stmt]) -> set[str]:
    """Thu thập toàn bộ tên biến/kiểu dữ liệu xuất hiện trong các AST node."""
    used: set[str] = set()
    for node in nodes:
        for child in ast.walk(node):
            if isinstance(child, ast.Name):
                used.add(child.id)
            elif isinstance(child, ast.Attribute):
                cur = child
                while isinstance(cur, ast.Attribute):
                    cur = cur.value
                if isinstance(cur, ast.Name):
                    used.add(cur.id)
    return used


def _extract_part(part: dict[str, Any], available_imports: set[str]) -> tuple[list[str], list[str]]:
    """Trích xuất (imports_lines, body_blocks) từ 1 file nguồn, bảo toàn decorator và comment gốc."""
    src_path = REPO_ROOT / part["path"]
    text = src_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    tree = ast.parse(text, filename=part["path"])

    include_defs: set[str] | None = part["include_defs"]
    exclude_defs: set[str] = part["exclude_defs"]
    strip_bases: set[str] = part["strip_bases"]

    body_nodes: list[ast.stmt] = []
    import_nodes: list[ast.Import | ast.ImportFrom] = []

    for idx, stmt in enumerate(tree.body):
        if idx == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue

        if isinstance(stmt, ast.ImportFrom):
            if stmt.module == "__future__" or _is_internal_module(stmt.module):
                continue
            import_nodes.append(stmt)
            continue

        if isinstance(stmt, ast.Import):
            if all(_is_internal_module(a.name) for a in stmt.names):
                continue
            import_nodes.append(stmt)
            continue

        if include_defs is not None:
            if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name in include_defs:
                body_nodes.append(stmt)
            continue

        if exclude_defs and isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name in exclude_defs:
                continue

        body_nodes.append(stmt)

    used_names = _collect_used_names(body_nodes) if include_defs is not None else None

    import_lines: list[str] = []
    for imp in import_nodes:
        if isinstance(imp, ast.Import):
            kept_aliases: list[ast.alias] = []
            for alias in imp.names:
                if _is_internal_module(alias.name):
                    continue
                bound = alias.asname or alias.name.split(".")[0]
                if bound in available_imports:
                    continue
                if used_names is not None and bound not in used_names:
                    continue
                kept_aliases.append(alias)
                available_imports.add(bound)
            if kept_aliases:
                parts_str = [f"{a.name} as {a.asname}" if a.asname else a.name for a in kept_aliases]
                import_lines.append(f"import {', '.join(parts_str)}")

        elif isinstance(imp, ast.ImportFrom):
            kept_aliases = []
            for alias in imp.names:
                bound = alias.asname or alias.name
                if bound in available_imports:
                    continue
                if used_names is not None and bound not in used_names:
                    continue
                kept_aliases.append(alias)
                available_imports.add(bound)
            if kept_aliases:
                parts_str = [f"{a.name} as {a.asname}" if a.asname else a.name for a in kept_aliases]
                mod = imp.module or ""
                import_lines.append(f"from {mod} import {', '.join(parts_str)}")

    body_blocks: list[str] = []
    prev_end = 0
    for stmt in body_nodes:
        first_lineno = stmt.decorator_list[0].lineno if getattr(stmt, "decorator_list", None) else stmt.lineno
        start_line = first_lineno - 1
        end_line = stmt.end_lineno

        if include_defs is None and not exclude_defs:
            comment_start = start_line
            while comment_start > prev_end:
                if lines[comment_start - 1].strip().startswith("#"):
                    comment_start -= 1
                else:
                    break
            start_line = comment_start

        block_lines = list(lines[start_line:end_line])
        if strip_bases and isinstance(stmt, ast.ClassDef):
            for base_name in strip_bases:
                pattern = re.compile(rf"^(class\s+{re.escape(stmt.name)})\(\s*{re.escape(base_name)}\s*\)\s*:")
                for k, bl in enumerate(block_lines):
                    if pattern.match(bl):
                        block_lines[k] = pattern.sub(r"\1:", bl)
                        break

        body_blocks.append("\n".join(block_lines))
        prev_end = end_line

    return import_lines, body_blocks


def render_cell_source(module_cfg: dict[str, Any], available_imports: set[str]) -> list[str]:
    """Kết xuất nội dung cell chuẩn Jupyter (`list[str]`)."""
    all_imports: list[str] = []
    all_blocks: list[str] = []

    for part in _normalize_sources(module_cfg["sources"]):
        imp_lines, blocks = _extract_part(part, available_imports)
        all_imports.extend(imp_lines)
        all_blocks.extend(blocks)

    sections: list[str] = []
    if all_imports:
        sections.append("\n".join(all_imports))
    if all_blocks:
        sections.append("\n\n".join(all_blocks))

    full_text = "\n\n".join(sections).strip() + "\n"
    raw_lines = full_text.splitlines(keepends=True)
    if raw_lines:
        raw_lines[-1] = raw_lines[-1].rstrip("\n")
    return raw_lines


def find_target_code_cell(cells: list[dict], section_prefix: str, header_prefix: str) -> int:
    """Tìm chỉ số cell code ngay sau tiêu đề Markdown tương ứng trong section mục tiêu."""
    in_section = section_prefix == header_prefix
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "markdown":
            continue
        first_line = "".join(cell.get("source", [])).strip().splitlines()[0].strip() if cell.get("source") else ""
        if section_prefix != header_prefix and first_line.startswith(section_prefix):
            in_section = True
            continue
        if in_section and first_line.startswith(header_prefix):
            if idx + 1 >= len(cells) or cells[idx + 1].get("cell_type") != "code":
                raise ValueError(f"Không tìm thấy cell code ngay sau '{first_line}' (index {idx}).")
            return idx + 1
    raise ValueError(f"Không tìm thấy tiêu đề '{header_prefix}' trong '{section_prefix}'.")


def sync_notebook(cfg: dict[str, Any], check_only: bool) -> bool:
    """Đồng bộ hoặc kiểm tra 1 notebook theo dict cấu hình."""
    notebook_rel: str = cfg["notebook"]
    nb_path = REPO_ROOT / notebook_rel
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]

    preexisting = cfg.get("preexisting_symbols")
    available_imports = set(preexisting) if preexisting is not None else set(DEFAULT_PREEXISTING_SYMBOLS)
    changed = False
    out_of_sync: list[str] = []

    modules: list[dict[str, Any]] = cfg["modules"]
    for mod in modules:
        cell_idx = find_target_code_cell(cells, mod["section"], mod["header"])
        expected_source = render_cell_source(mod, available_imports)
        current_source = cells[cell_idx].get("source", [])

        if "".join(current_source) != "".join(expected_source):
            changed = True
            out_of_sync.append(f"cell {cell_idx} ({mod['header']})")
            if not check_only:
                cells[cell_idx]["source"] = expected_source
                cells[cell_idx]["outputs"] = []
                cells[cell_idx]["execution_count"] = None

    if check_only:
        if out_of_sync:
            print(
                f"[OUT OF SYNC] {notebook_rel}: lệch tại {', '.join(out_of_sync)}. "
                "Hãy chạy: python scripts/sync_notebooks.py",
                file=sys.stderr,
            )
            return False
        print(f"[PASS] {notebook_rel} đã đồng bộ với src/ ({len(modules)} cells).")
        return True

    if changed:
        nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[UPDATED] Đã đồng bộ {notebook_rel} ({len(out_of_sync)} cells cập nhật).")
    else:
        print(f"[UNCHANGED] {notebook_rel} đã khớp với src/.")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Đồng bộ mã từ src/ vào ## 5 và ## 6 của các notebook.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Chỉ kiểm tra notebook đã khớp với src/ hay chưa (dùng cho CI).",
    )
    args = parser.parse_args(argv)

    ok = True
    for cfg in NOTEBOOK_CONFIGS:
        if not sync_notebook(cfg, check_only=args.check):
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
