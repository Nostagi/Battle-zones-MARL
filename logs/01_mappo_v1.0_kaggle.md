# Log Thực nghiệm: `<TÊN_THUẬT_TOÁN>` — Phiên bản `<v1.X>`

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-01-12`
- **Notebook:** `notebooks/A_policy_based.ipynb`
- **Link Kaggle Version:** 
- **Phần cứng Kaggle:** `GPU T4 x2`
- **Chế độ chạy:** `Full Run`
- **Tham chiếu thiết kế:** `Active Spec v1.0` (`ADR-001`)

---

## 2. Raw Output Summary (Copy-Paste trực tiếp từ Cell cuối trên Kaggle)

```json
{
  "algorithm": "mappo",
  "family": "policy-based",
  "spec_version": "v1.0-ADR-001",
  "run_mode": "train_and_eval_a",
  "smoke_test": false,
  "hardware": {
    "device": "cuda",
    "gpu_name": "Tesla T4",
    "cpu_cores": 4
  },
  "timing_seconds": {
    "easy": 1080.16,
    "hard": 2218.93,
    "total_train": 3299.09,
    "limit": 3600
  },
  "train_tail": {
    "easy_last": {
      "iter": 332,
      "env_steps": 84992,
      "minutes": 17.983,
      "episodes": 334,
      "selfplay": true,
      "snapshots": 9,
      "loss": 0.0055,
      "actor_loss": -0.0026,
      "critic_loss": 0.0274,
      "entropy": 1.86,
      "win": 0.7,
      "death_pct": 71.97530864197532
    },
    "hard_last": {
      "iter": 560,
      "env_steps": 143360,
      "minutes": 36.98,
      "episodes": 561,
      "selfplay": true,
      "snapshots": 10,
      "loss": 0.0,
      "actor_loss": 0.0,
      "critic_loss": 0.0,
      "entropy": 0.0,
      "win": 0.7,
      "death_pct": 71.85185185185186
    }
  },
  "pfsp_pool": {
    "easy": {
      "num_snapshots": 9,
      "total_added": 9,
      "win_ema": {
        "random": 0.999,
        "snap_1": 1.0,
        "snap_2": 0.926,
        "snap_3": 0.991,
        "snap_4": 0.411,
        "snap_5": 0.815,
        "snap_6": 0.894,
        "snap_7": 0.785,
        "snap_8": 0.357,
        "snap_9": 0.383
      }
    },
    "hard": {
      "num_snapshots": 10,
      "total_added": 19,
      "win_ema": {
        "random": 1.0,
        "snap_1": 1.0,
        "snap_11": 0.89,
        "snap_12": 0.785,
        "snap_3": 0.575,
        "snap_13": 0.929,
        "snap_14": 0.858,
        "snap_15": 0.647,
        "snap_16": 0.596,
        "snap_17": 0.657,
        "snap_18": 0.591,
        "snap_19": 0.726
      }
    }
  },
  "tactical_behavior_hard": {
    "setting": "hard",
    "episodes_analyzed": 5,
    "wounded_steps": 1349,
    "wounded_on_green_pct": 1.7,
    "wounded_on_red_pct": 8.08,
    "healthy_on_green_pct": 6.22,
    "healthy_on_red_pct": 8.08,
    "valid_attack_precision_pct": 100.0
  },
  "subtask_a_eval": [
    {
      "experiment": "easy_to_easy",
      "setting": "easy",
      "opponent": "random",
      "episodes": 20,
      "eval_seed": 20261216,
      "status": "evaluated",
      "metrics": {
        "setting": "easy",
        "episodes": 20,
        "win": 1.0,
        "draw": 0.0,
        "loss": 0.0,
        "kill_pct": 99.93827160493827,
        "death_pct": 0.0,
        "kd_ratio": 1619.0,
        "mean_len": 108.05
      }
    },
    {
      "experiment": "easy_to_easy",
      "setting": "easy",
      "opponent": "base_policy",
      "episodes": 20,
      "eval_seed": 20261216,
      "status": "evaluated",
      "metrics": {
        "setting": "easy",
        "episodes": 20,
        "win": 0.85,
        "draw": 0.0,
        "loss": 0.15,
        "kill_pct": 96.9753086419753,
        "death_pct": 86.11111111111111,
        "kd_ratio": 1.1261648745519712,
        "mean_len": 235.25
      }
    },
    {
      "experiment": "hard_to_hard",
      "setting": "hard",
      "opponent": "random",
      "episodes": 50,
      "eval_seed": 20261216,
      "status": "evaluated",
      "metrics": {
        "setting": "hard",
        "episodes": 50,
        "win": 1.0,
        "draw": 0.0,
        "loss": 0.0,
        "kill_pct": 100.0,
        "death_pct": 0.0,
        "kd_ratio": 4050.0,
        "mean_len": 57.78
      }
    },
    {
      "experiment": "hard_to_hard",
      "setting": "hard",
      "opponent": "base_policy",
      "episodes": 50,
      "eval_seed": 20261216,
      "status": "evaluated",
      "metrics": {
        "setting": "hard",
        "episodes": 50,
        "win": 1.0,
        "draw": 0.0,
        "loss": 0.0,
        "kill_pct": 99.65432098765432,
        "death_pct": 65.80246913580247,
        "kd_ratio": 1.5144465290806755,
        "mean_len": 127.96
      }
    },
    {
      "experiment": "easy_to_hard",
      "setting": "hard",
      "opponent": "random",
      "episodes": 50,
      "eval_seed": 20261216,
      "status": "evaluated",
      "metrics": {
        "setting": "hard",
        "episodes": 50,
        "win": 1.0,
        "draw": 0.0,
        "loss": 0.0,
        "kill_pct": 99.87654320987654,
        "death_pct": 0.0,
        "kd_ratio": 4045.0,
        "mean_len": 147.1
      }
    },
    {
      "experiment": "easy_to_hard",
      "setting": "hard",
      "opponent": "base_policy",
      "episodes": 50,
      "eval_seed": 20261216,
      "status": "evaluated",
      "metrics": {
        "setting": "hard",
        "episodes": 50,
        "win": 0.76,
        "draw": 0.02,
        "loss": 0.22,
        "kill_pct": 92.49382716049382,
        "death_pct": 83.4074074074074,
        "kd_ratio": 1.1089402013025458,
        "mean_len": 287.84
      }
    }
  ],
  "subtask_b_eval": null
}
```

---

## 3. Lỗi hoặc Bất thường Ghi nhận trong Terminal (nếu có)

```text
Không có lỗi
```

---

## 4. Nhận xét & Quyết định Nghiên cứu Tiếp theo

- **Điểm mạnh quan sát được:**
  - ...
- **Điểm yếu / Hạn chế cần khắc phục:**
  - ...
- **Quyết định tiếp theo:**
  - [ ] Giữ nguyên làm bản nộp Subtask A.
  - [ ] Tinh chỉnh lên bản tiếp theo (nhớ ghi thêm `ADR-00X` vào `docs/project/03_THEORY_AND_DESIGN_EVOLUTION.md`).
