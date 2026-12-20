# Tối ưu hóa Lập lịch Nhiệm vụ Chụp ảnh Vệ tinh Quan sát Trái Đất bằng Thuật toán lai SFO–NRBO

[English](README.md) | **Tiếng Việt**

Bộ khung tối ưu hóa tái lập được, **nghiên cứu đánh giá STEP 0 nghiêm ngặt**, và **Mission Control Dashboard 3D chạy hoàn toàn offline** cho bài toán **Lập lịch nhiệm vụ chụp ảnh chùm vệ tinh quan sát Trái Đất (EOS)**, so sánh `Greedy`, `GA`, `SFO`, `NRBO`, thuật toán lai `SFO–NRBO` (`AB-F`), đối chứng ngẫu nhiên (`AB-R`) và các phép ablation (`no-NRSR`, `no-TAO`).

> [!IMPORTANT]
> **Kết luận thực nghiệm STEP 0 (`CONFIRM_v2`, N=30 seed, 6 kịch bản `test_*` độc lập, 1.266 lần chạy, 100% khả thi):** **`ADJUST` (ĐIỀU CHỈNH)**.
> `SFO–NRBO` vượt trội `Greedy` trên **6/6** kịch bản kiểm thử (`+7,23%` trung vị lợi nhuận) và hơn `SFO` trên **4/6** (`+0,39%`). Tuy nhiên, khi áp dụng công bằng khởi tạo heuristic chung và giới hạn bước `NRSR` cho mọi thuật toán, `NRBO` độc lập (hơn `+0,61%`) và `GA` (hơn `+2,44%`, hạng Friedman `1,00`, `p = 0,00146`) hoạt động tốt hơn cấu hình lai tuần tự `SFO–NRBO` hiện tại, đồng thời `AB-F` chưa vượt đối chứng ngẫu nhiên `AB-R` (`p = 1,0`). Báo cáo trung thực đầy đủ nằm tại [docs/step0_decision_report.md](docs/step0_decision_report.md).

---

## Tính năng chính

- **Mô hình toán học & Bộ kiểm tra tính hợp lệ độc lập** ([docs/mathematical_model.md](docs/mathematical_model.md)): Tối đa hóa `Total Profit` thỏa mãn nghiêm ngặt 4 ràng buộc cốt lõi — **Visibility**, **Uniqueness**, **Non-overlap**, và **Transition time phụ thuộc góc quay** (`CV = 0,0` trên toàn bộ 2.118 lần chạy).
- **12 kịch bản quỹ đạo Kepler + J2 (`data/scenarios/`)**: `6 dev` + `6 held-out test` phủ quy mô **3–10 vệ tinh** và **50–500 yêu cầu**, kèm bài toán nhỏ 5 nhiệm vụ kiểm chứng vét cạn chính xác (`data/toy/toy_manual_5tasks.json`) và adapter đọc trực tiếp JSON của `EOS-Bench`.
- **Random-Key Encoding & Greedy Decoder dùng chung**: Đảm bảo mọi thuật toán dùng chung một biểu diễn nghiệm, một bộ giải mã chèn khoảng trống khả thi và một bộ đếm ngân sách `EvalBudgetTracker` (`max_fe`).
- **Bộ thuật toán đã kiểm chứng** ([docs/algorithm_verification.md](docs/algorithm_verification.md)): `Greedy` (4 chiến lược), `GA` (`BLX-α`), `SFO` (Shadravan 2019), `NRBO` (Sowmya 2024 — đối chiếu trực tiếp mã gốc `NRBO.m`/`SearchRule.m`), `SFO–NRBO (AB-F)`, `SFO–RandCtrl (AB-R)`, `no-TAO`, `no-NRSR`.
- **Phân tích thống kê & 5 biểu đồ chuẩn STEP 0**: Friedman, Wilcoxon signed-rank + hiệu chỉnh Holm–Bonferroni, bootstrap 95% CI, Vargha–Delaney $A_{12}$ / Cliff's $\delta$, phân rã đóng góp toán tử, cổng quyết định `G0–G7` và đủ 5 hình bắt buộc.
- **Mission Control Dashboard 3D Offline**: Không phụ thuộc Internet/CDN; địa cầu 3D có bản đồ lục địa CC0, quỹ đạo vệ tinh J2, hình nón footprint khi đang chụp, trạng thái mục tiêu `Waiting → Scheduled → Capturing → Completed`, liên kết hai chiều Gantt ↔ Globe, chạy tối ưu trực tiếp từ backend Python, xuất CSV/JSON và tab xem kết quả + biểu đồ STEP 0.

---

## Hướng dẫn chạy nhanh

Yêu cầu **Python ≥ 3.10** cùng `numpy`, `scipy`, `pandas`, `matplotlib` (và `pytest` để chạy test).

```bash
# Cài đặt gói (hoặc dùng PYTHONPATH=src)
pip install -e ".[dev]"

# Chạy toàn bộ 12 kiểm thử tự động
pytest -v

# Mở Mission Control Dashboard 3D offline tại http://127.0.0.1:8765
python -m eos_sched.dashboard
```

### Tái lập thực nghiệm & biểu đồ

```bash
PYTHONPATH=src python -m eos_sched.cli generate-data
PYTHONPATH=src python -m eos_sched.cli run-experiment --protocol configs/protocol_step0_pilot.json --out results/pilot --workers 8
PYTHONPATH=src python -m eos_sched.cli run-experiment --protocol configs/protocol_step0_pilot_v2.json --out results/pilot_v2 --workers 8
PYTHONPATH=src python -m eos_sched.cli run-experiment --protocol configs/protocol_confirm.json --out results/confirm --workers 8
PYTHONPATH=src python -m eos_sched.cli analyze --results-dir results/confirm --focal sfo_nrbo
```

---

## Tóm tắt kết quả xác nhận (`CONFIRM_v2`, N = 30 seed, 1.500 FE)

| Thuật toán | Hạng Friedman ↓ | Thắng/Hòa/Thua (`SFO-NRBO` so với) | So sánh trung vị |
|---|---:|---:|---:|
| `GA` (Random-Key, BLX-α) | **1,00** | 0 / 0 / 6 | `GA` cao hơn `+2,44%` (`p_raw=0,031`) |
| `NRBO` (bounded NRSR + TAO) | **2,50** | 1 / 0 / 5 | `NRBO` cao hơn `+0,61%` (`p_raw=0,063`) |
| `SFO-NRBO (no TAO)` | 4,33 | 2 / 0 / 4 | `+0,18%` (`p_raw=1,0`) |
| `SFO-RandCtrl (AB-R)` | 4,50 | 2 / 0 / 4 | `+0,21%` (`p_raw=1,0`) |
| `SFO-NRBO (no NRSR)` | 4,75 | 1 / 1 / 4 | `+0,04%` (`p_raw=0,563`) |
| **`SFO-NRBO (AB-F)`** | **5,25** | — | — |
| `SFO` (Shadravan 2019) | 5,67 | 4 / 0 / 2 | `SFO-NRBO` cao hơn `+0,39%` (`p_raw=0,25`) |
| `Greedy (Priority)` | — | 6 / 0 / 0 | `SFO-NRBO` cao hơn **`+7,23%`** (`p_raw=0,031`) |

Xem chi tiết số liệu từng kịch bản, phân tích nguyên nhân Pilot v1 → v2 → Confirm v2 và mẫu giải trình hội đồng tại [docs/step0_decision_report.md](docs/step0_decision_report.md).

---

## Tài liệu kỹ thuật

- [Mô hình toán học và 4 ràng buộc cốt lõi](docs/mathematical_model.md)
- [Phiếu kiểm chứng thuật toán (STEP 0.1)](docs/algorithm_verification.md)
- [Phiếu bài toán và giả thuyết bổ trợ (STEP 0.2)](docs/problem_complementarity.md)
- [Biên bản đánh giá và quyết định STEP 0](docs/step0_decision_report.md)

## Tài liệu tham khảo

- Shadravan, S., Naji, H. R., & Bardsiri, V. K. (2019). *The Sailfish Optimizer: A novel nature-inspired metaheuristic algorithm for solving constrained engineering optimization problems*. Engineering Applications of Artificial Intelligence, 80, 20–34.
- Sowmya, R., Premkumar, M., & Jangir, P. (2024). *Newton-Raphson-based optimizer: A new population-based metaheuristic algorithm for continuous optimization problems*. Engineering Applications of Artificial Intelligence, 128, 107532.
- Yin, Q. et al. (2026). *EOS-Bench: A Comprehensive Benchmark for Earth Observation Satellite Scheduling*. `arXiv:2604.25782` · https://github.com/Ethan19YQ/EOS-Bench
