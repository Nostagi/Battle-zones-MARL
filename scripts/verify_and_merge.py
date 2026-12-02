#!/usr/bin/env python3
"""
Công cụ Kiểm thử Tự động (TDD) & Gộp Kết quả Subtask A cho dự án Battle-Zones MARL.

Chức năng:
1. --verify: Kiểm tra 2 notebook nộp bài (A_policy_based.ipynb & A_value_based.ipynb):
   - Định dạng JSON hợp lệ và cú pháp Python AST chuẩn cho toàn bộ code cells.
   - Bảo toàn nguyên vẹn hàm đánh giá chính thức (EVAL_SEED = 2026_12_16, run_episode, evaluate).
   - Cấm tuyệt đối việc sử dụng base_policy / base_policy_hard.pt trong vòng lặp huấn luyện.
   - Tuân thủ giới hạn thời gian TRAINING_LIMIT_SECONDS = 3600s và dùng time.monotonic().
   - Có đầy đủ cơ chế kiểm định TorchScript (finite check, shape (81, 21)) và cell sẵn sàng cho Subtask B (results_B.json).
2. --merge: Gộp kết quả JSON riêng lẻ của 2 thuật toán (MAPPO + QMIX) thành file results_A.json
   duy nhất chứa đủ 480 episodes đánh giá theo yêu cầu tại baseline/README.md.
3. --self-test-merge: Chạy kiểm thử đơn vị cho chức năng --merge trên dữ liệu giả lập.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_NOTEBOOKS = [
    ("policy-based", REPO_ROOT / "notebooks" / "A_policy_based.ipynb"),
    ("value-based", REPO_ROOT / "notebooks" / "A_value_based.ipynb"),
]

REQUIRED_DOCS = [
    REPO_ROOT / "AGENTS.md",
    REPO_ROOT / "ARCHITECTURE.md",
    REPO_ROOT / "docs" / "project" / "01_PROJECT_OVERVIEW.md",
    REPO_ROOT / "docs" / "project" / "02_STRICT_RULES_AND_CHECKLIST.md",
    REPO_ROOT / "docs" / "project" / "03_THEORY_AND_DESIGN_EVOLUTION.md",
    REPO_ROOT / "docs" / "project" / "04_KAGGLE_EXECUTION_GUIDE.md",
    REPO_ROOT / "logs" / "README.md",
    REPO_ROOT / "logs" / "TEMPLATE_RUN_LOG.md",
    REPO_ROOT / "logs" / "00_baseline_empirical_diagnosis.md",
]


def verify_docs() -> list[str]:
    """Kiểm tra sự tồn tại và nội dung tối thiểu của hệ thống tài liệu .md."""
    errors: list[str] = []
    for doc in REQUIRED_DOCS:
        if not doc.is_file():
            errors.append(f"[MISSING DOC] Chưa tìm thấy tài liệu bắt buộc: {doc.relative_to(REPO_ROOT)}")
        else:
            content = doc.read_text(encoding="utf-8").strip()
            if len(content) < 200:
                errors.append(f"[EMPTY/SHORT DOC] Tài liệu quá ngắn (<200 ký tự): {doc.relative_to(REPO_ROOT)}")
    agents_md = REPO_ROOT / "AGENTS.md"
    if agents_md.is_file():
        raw = agents_md.read_text(encoding="utf-8")
        if raw.startswith("---\n"):
            errors.append("[AGENTS.md RULE] AGENTS.md độc lập không được dùng YAML frontmatter.")
        if len(raw.encode("utf-8")) > 24000:
            errors.append("[AGENTS.md SIZE] AGENTS.md vượt quá giới hạn 24KB của Antigravity.")
    return errors


def verify_notebook(expected_family: str, nb_path: Path) -> list[str]:
    """Kiểm tra cấu trúc, cú pháp AST và toàn bộ ràng buộc luật chơi trên 1 notebook."""
    errors: list[str] = []
    rel = nb_path.relative_to(REPO_ROOT)

    if not nb_path.is_file():
        return [f"[MISSING NOTEBOOK] Chưa tìm thấy notebook: {rel}"]

    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"[INVALID JSON] {rel}: {exc}"]

    cells = nb.get("cells", [])
    if len(cells) < 12:
        errors.append(f"[CELL COUNT] {rel}: Số lượng cell quá ít ({len(cells)} < 12).")

    code_cells: list[tuple[int, str]] = []
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") == "code":
            src = "".join(cell.get("source", []))
            code_cells.append((idx, src))
            try:
                ast.parse(src, filename=f"{rel}#cell_{idx}")
            except SyntaxError as syn_err:
                errors.append(f"[SYNTAX ERROR] {rel} cell {idx}: {syn_err}")

    full_code = "\n\n".join(src for _, src in code_cells)

    # 1. Kiểm tra định danh thuật toán và họ thuật toán
    if f"ALG_FAMILY = '{expected_family}'" not in full_code and f'ALG_FAMILY = "{expected_family}"' not in full_code:
        errors.append(f"[CONTRACT] {rel}: Thiếu hoặc sai ALG_FAMILY = '{expected_family}'.")

    # 2. Kiểm tra hàm đánh giá chính thức và hạt giống chuẩn
    required_eval_tokens = [
        "EVAL_SEED = 2026_12_16",
        "def run_episode(env, red_policy, blue_policy, seed, record=False):",
        "def evaluate(red_policy, blue_policy, setting, n_episodes=20, seed=EVAL_SEED, max_cycles=500):",
        "('easy_to_easy', 'easy', policy_easy, 20)",
        "('hard_to_hard', 'hard', policy_hard, 50)",
        "('easy_to_hard', 'hard', policy_easy, 50)",
    ]
    normalized_code = full_code.replace('"', "'")
    for token in required_eval_tokens:
        norm_tok = token.replace('"', "'")
        if norm_tok not in normalized_code:
            errors.append(f"[OFFICIAL EVAL] {rel}: Thiếu thành phần đánh giá bất biến: {token}")

    # 3. Kiểm tra ngân sách thời gian 60 phút và đồng hồ đơn điệu
    budget_tokens = [
        "TRAINING_LIMIT_SECONDS = 60 * 60",
        "time.monotonic()",
        "assert train_seconds_used <= TRAINING_LIMIT_SECONDS + 2",
    ]
    for token in budget_tokens:
        if token not in full_code:
            errors.append(f"[BUDGET GUARD] {rel}: Thiếu kiểm soát ngân sách 60 phút: {token}")

    # 4. Kiểm tra CẤM dùng base_policy trong hàm train_one_setting / opponent pool
    for idx, src in code_cells:
        if "def train_one_setting" in src or "class PFSPPool" in src:
            if "base_policy" in src:
                errors.append(
                    f"[FORBIDDEN BASELINE] {rel} cell {idx}: Phát hiện tham chiếu 'base_policy' "
                    f"bên trong logic huấn luyện! Luật dự án cấm dùng base_policy để train."
                )
        if "TRAIN_OPPONENT_MODE" in src and "'mixed'" in src.replace('"', "'"):
            errors.append(
                f"[FORBIDDEN MIXED MODE] {rel} cell {idx}: Không được để chế độ 'mixed' dùng base_policy."
            )

    # 5. Kiểm tra hợp đồng TorchScript & tránh lỗi -inf làm gãy torch.isfinite
    if "torch.isfinite(logits).all()" not in full_code:
        errors.append(f"[TORCHSCRIPT CHECK] {rel}: Thiếu kiểm tra torch.isfinite(logits).all().")
    if "logits.shape == (81, 21)" not in full_code and "logits.shape==(81,21)" not in full_code:
        errors.append(f"[TORCHSCRIPT CHECK] {rel}: Thiếu kiểm tra logits.shape == (81, 21).")
    if "-float('inf')" in normalized_code or "float('-inf')" in normalized_code:
        errors.append(
            f"[FINITE LOGITS RISK] {rel}: Không dùng -inf cho action mask vì sẽ vi phạm assert torch.isfinite(logits).all(); hãy dùng -1e8."
        )

    # 6. Kiểm tra sẵn sàng cho Subtask B trước Code Freeze (08/12)
    if "results_B.json" not in full_code or "SUBTASK_B_BASELINES" not in full_code:
        errors.append(f"[SUBTASK B READY] {rel}: Thiếu cell đánh giá Subtask B xuất results_B.json.")

    return errors


def merge_results_a(
    policy_json_path: Path,
    value_json_path: Path,
    output_path: Path,
    nominated_policy: str,
) -> dict:
    """Gộp kết quả đánh giá của cả 2 họ thuật toán thành 1 file results_A.json chuẩn nộp bài."""
    pol_data = json.loads(policy_json_path.read_text(encoding="utf-8"))
    val_data = json.loads(value_json_path.read_text(encoding="utf-8"))

    if pol_data.get("family") != "policy-based":
        raise ValueError(f"File {policy_json_path} không phải họ 'policy-based'.")
    if val_data.get("family") != "value-based":
        raise ValueError(f"File {value_json_path} không phải họ 'value-based'.")

    for label, d in [("policy-based", pol_data), ("value-based", val_data)]:
        if d.get("training_seconds", 9999) > 3602:
            raise ValueError(f"Thuật toán {label} vượt quá ngân sách 60 phút: {d.get('training_seconds')}s")
        rows = d.get("rows", [])
        if len(rows) != 6:
            raise ValueError(f"Thuật toán {label} phải có đúng 6 dòng đánh giá, hiện có {len(rows)}.")

    combined = {
        "project": "MAgent Battle-Zones — Subtask A",
        "eval_seed": 2026_12_16,
        "nominated_policy_for_subtask_b": nominated_policy,
        "algorithms": {
            "policy_based": pol_data,
            "value_based": val_data,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")
    return combined


def self_test_merge() -> None:
    """Kiểm thử đơn vị cho hàm merge_results_a trên dữ liệu giả lập."""
    dummy_rows = [
        {"experiment": exp, "opponent": opp, "status": "evaluated", "metrics": {"win": 0.8}}
        for exp in ("easy_to_easy", "hard_to_hard", "easy_to_hard")
        for opp in ("random", "base_policy")
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        p_file = tmp / "mappo_results_A.json"
        v_file = tmp / "qmix_results_A.json"
        out_file = tmp / "results_A.json"

        p_file.write_text(
            json.dumps({
                "algorithm": "mappo",
                "family": "policy-based",
                "training_seconds": 3290.5,
                "rows": dummy_rows,
            }),
            encoding="utf-8",
        )
        v_file.write_text(
            json.dumps({
                "algorithm": "qmix",
                "family": "value-based",
                "training_seconds": 3285.0,
                "rows": dummy_rows,
            }),
            encoding="utf-8",
        )

        merged = merge_results_a(p_file, v_file, out_file, nominated_policy="mappo_hard.pt")
        assert out_file.is_file()
        assert merged["nominated_policy_for_subtask_b"] == "mappo_hard.pt"
        assert len(merged["algorithms"]["policy_based"]["rows"]) == 6
        assert len(merged["algorithms"]["value_based"]["rows"]) == 6
    print("[PASS] Unit test merge_results_a (480 episodes schema & budget assertions).")


def main() -> int:
    parser = argparse.ArgumentParser(description="TDD Verifier & Results Merger for Battle-Zones MARL")
    parser.add_argument("--verify", action="store_true", help="Kiểm định toàn bộ tài liệu và 2 notebook")
    parser.add_argument("--self-test-merge", action="store_true", help="Chạy unit test cho bộ gộp results_A.json")
    parser.add_argument("--merge", action="store_true", help="Gộp 2 file JSON kết quả thành results_A.json")
    parser.add_argument("--policy-json", type=Path, help="Đường dẫn tới mappo_results_A.json")
    parser.add_argument("--value-json", type=Path, help="Đường dẫn tới qmix_results_A.json")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs" / "results_A.json")
    parser.add_argument("--nominate", type=str, default="mappo_hard.pt", help="Tên file policy đề cử cho Subtask B")
    args = parser.parse_args()

    exit_code = 0

    if args.self_test_merge:
        self_test_merge()

    if args.verify:
        all_errors: list[str] = []
        all_errors.extend(verify_docs())
        for fam, nb_path in REQUIRED_NOTEBOOKS:
            all_errors.extend(verify_notebook(fam, nb_path))

        if all_errors:
            print(f"[FAIL] Phát hiện {len(all_errors)} lỗi kiểm định:")
            for err in all_errors:
                print("  -", err)
            exit_code = 1
        else:
            print("[PASS] Toàn bộ tài liệu .md và 2 notebook (MAPPO & QMIX) đạt 100% tiêu chuẩn kỹ thuật & luật dự án!")

    if args.merge:
        if not args.policy_json or not args.value_json:
            print("[ERROR] Cần truyền cả --policy-json và --value-json khi dùng --merge.")
            return 1
        merged = merge_results_a(args.policy_json, args.value_json, args.output, args.nominate)
        print(f"[PASS] Đã gộp thành công kết quả 2 thuật toán vào: {args.output}")
        print(f"       Policy đề cử Subtask B: {merged['nominated_policy_for_subtask_b']}")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
