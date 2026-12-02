# Log Thực nghiệm: `<TÊN_THUẬT_TOÁN>` — Phiên bản `<v1.X>`

## 1. Thông tin Phiên chạy (Metadata)

- **Ngày chạy:** `2026-01-12`
- **Notebook:** `notebooks/A_value_based.ipynb`
- **Link Kaggle Version:** 
- **Phần cứng Kaggle:** `GPU T4 x2` 
- **Chế độ chạy:** `Full Run`
- **Tham chiếu thiết kế:** `Active Spec v1.0` (`ADR-001`)

---

## 2. Raw Output Summary (Copy-Paste trực tiếp từ Cell cuối trên Kaggle)

```json
{
  "algorithm": "qmix",
  "family": "value-based",
  "spec_version": "v1.0-ADR-001",
  "run_mode": "train_and_eval_a",
  "smoke_test": false,
  "hardware": {
    "device": "cuda",
    "gpu_name": "Tesla T4",
    "cpu_cores": 4
  },
  "timing_seconds": {
    "easy": 1084.4,
    "hard": 2218.76,
    "total_train": 3303.16,
    "limit": 3600
  },
  "train_tail": {
    "easy_last": {
      "env_steps": 15200,
      "minutes": 17.609,
      "episodes": 40,
      "epsilon": 0.05,
      "selfplay": true,
      "snapshots": 8,
      "updates": 3761,
      "loss": 0.0319,
      "qmix_loss": 0.0045,
      "ind_loss": 0.0549,
      "win": 0.4,
      "death_pct": 90.49382716049384
    },
    "hard_last": {
      "env_steps": 31200,
      "minutes": 36.235,
      "episodes": 138,
      "epsilon": 0.05,
      "selfplay": true,
      "snapshots": 8,
      "updates": 7761,
      "loss": 0.0723,
      "qmix_loss": 0.04,
      "ind_loss": 0.0647,
      "win": 0.4,
      "death_pct": 79.62962962962963
    }
  },
  "pfsp_pool": {
    "easy": {
      "num_snapshots": 8,
      "total_added": 8,
      "win_ema": {
        "random": 0.864,
        "snap_1": 0.06,
        "snap_2": 0.222,
        "snap_3": 0.639,
        "snap_4": 0.307,
        "snap_5": 0.489,
        "snap_6": 0.591,
        "snap_7": 0.361,
        "snap_8": 0.5
      }
    },
    "hard": {
      "num_snapshots": 8,
      "total_added": 17,
      "win_ema": {
        "random": 0.986,
        "snap_1": 0.625,
        "snap_11": 0.585,
        "snap_12": 0.428,
        "snap_13": 0.435,
        "snap_14": 0.361,
        "snap_15": 0.307,
        "snap_16": 0.639,
        "snap_17": 0.425
      }
    }
  },
  "tactical_behavior_hard": {
    "setting": "hard",
    "episodes_analyzed": 5,
    "wounded_steps": 1764,
    "wounded_on_green_pct": 4.93,
    "wounded_on_red_pct": 10.77,
    "healthy_on_green_pct": 8.64,
    "healthy_on_red_pct": 13.3,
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
        "kill_pct": 100.0,
        "death_pct": 0.0,
        "kd_ratio": 1620.0,
        "mean_len": 58.25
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
        "win": 0.5,
        "draw": 0.0,
        "loss": 0.5,
        "kill_pct": 83.39506172839506,
        "death_pct": 81.85185185185185,
        "kd_ratio": 1.0188536953242835,
        "mean_len": 483.5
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
        "mean_len": 68.94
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
        "win": 0.64,
        "draw": 0.02,
        "loss": 0.34,
        "kill_pct": 95.23456790123457,
        "death_pct": 85.58024691358025,
        "kd_ratio": 1.112810155799192,
        "mean_len": 301.32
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
        "kill_pct": 100.0,
        "death_pct": 0.0,
        "kd_ratio": 4050.0,
        "mean_len": 72.48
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
        "win": 0.3,
        "draw": 0.02,
        "loss": 0.68,
        "kill_pct": 79.45679012345678,
        "death_pct": 85.80246913580247,
        "kd_ratio": 0.9260431654676259,
        "mean_len": 474.0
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
