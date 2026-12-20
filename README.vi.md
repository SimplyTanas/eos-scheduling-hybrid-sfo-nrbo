# Tối ưu hóa Lập lịch Nhiệm vụ Chụp ảnh Vệ tinh Quan sát Trái Đất bằng Thuật toán lai SFO–NRBO

[English](README.md) | **Tiếng Việt**

Đặc tả bài toán và định hướng nghiên cứu tối ưu hóa **Lập lịch nhiệm vụ chụp ảnh cho chùm vệ tinh quan sát Trái Đất (Earth Observation Satellite — EOS)** bằng thuật toán metaheuristic lai giữa **Sailfish Optimizer (SFO)** và **Newton-Raphson-Based Optimizer (NRBO)**.

> [!NOTE]
> **Trạng thái kho lưu trữ:** Dự án hiện đang ở giai đoạn **đặc tả bài toán và thiết kế thuật toán**. Mã nguồn, bộ dữ liệu benchmark và kịch bản thực nghiệm sẽ được cập nhật ở giai đoạn tiếp theo.

---

## Tổng quan bài toán

Trong hệ thống chùm vệ tinh quan sát Trái Đất, mỗi yêu cầu chụp ảnh đi kèm vị trí mục tiêu, mức độ ưu tiên và các cửa sổ thời gian quan sát khả thi. Do số lượng yêu cầu thường vượt quá năng lực thực hiện của chùm vệ tinh, bộ lập lịch cần đồng thời quyết định:

1. **Lựa chọn nhiệm vụ:** Yêu cầu chụp ảnh nào được chọn thực hiện.
2. **Phân công vệ tinh:** Giao từng nhiệm vụ đã chọn cho vệ tinh nào.
3. **Lập lịch thời gian khả thi:** Thời điểm bắt đầu/kết thúc thỏa mãn cửa sổ quan sát, không chồng lấn và tuân thủ các ràng buộc chuyển góc/vận hành.

Mục tiêu là tối đa hóa tổng giá trị nhiệm vụ (trọng số ưu tiên) đồng thời đảm bảo lịch hoàn toàn hợp lệ. Phạm vi dự án tập trung hoàn toàn vào bài toán tối ưu tổ hợp/lập lịch — không xử lý nội dung ảnh vệ tinh hay điều khiển vệ tinh thực tế.

---

## Phương pháp đề xuất: Thuật toán lai SFO–NRBO

- **Sailfish Optimizer (SFO):** Thuật toán metaheuristic mô phỏng cơ chế săn mồi luân phiên của cá buồm đối với đàn cá mòi, sử dụng tham số *Attack Power* giảm dần theo thời gian để cân bằng động giữa thăm dò toàn cục (*exploration*) và khai thác cục bộ (*exploitation*), hạn chế rơi vào cực trị địa phương.
- **Newton-Raphson-Based Optimizer (NRBO):** Toán tử tìm kiếm giúp tăng cường khả năng khai thác và tinh chỉnh nghiệm quanh các vùng tiềm năng.
- **Nguyên tắc thiết kế thuật toán lai:**
  - Kết hợp có cơ sở giữa hai cơ chế bổ trợ thăm dò và khai thác.
  - Đánh giá công bằng với các thuật toán đối chứng và từng thuật toán đơn lẻ trong cùng ngân sách đánh giá và kiểm định thống kê qua nhiều seed.
  - Tách biệt rõ ràng lõi tối ưu và cơ chế mã hóa/giải mã, sửa nghiệm hợp lệ cho các ràng buộc bài toán.

---

## Lộ trình triển khai dự kiến

- [ ] Hình thức hóa mô hình toán học (biến quyết định, hàm mục tiêu, ràng buộc cứng/mềm).
- [ ] Xây dựng các kịch bản dữ liệu lập lịch chùm vệ tinh (mục tiêu, độ ưu tiên, cửa sổ quan sát, thời gian chuyển đổi).
- [ ] Cài đặt cơ chế mã hóa/giải mã lịch, sửa nghiệm khả thi và hàm đánh giá.
- [ ] Cài đặt các phương pháp đối chứng, `SFO` thuần, `NRBO` thuần và thuật toán lai `SFO–NRBO`.
- [ ] Chạy thực nghiệm đa seed công bằng kèm phân tích hội tụ và kiểm định thống kê.

---

## Công nghệ dự kiến

- **Ngôn ngữ:** Python >= 3.10
- **Thư viện:** `numpy`, `scipy`, `pandas`, `matplotlib`

---

## Tài liệu tham khảo

- Shadravan, S., Naji, H. R., & Bardsiri, V. K. (2019). *The Sailfish Optimizer: A novel nature-inspired metaheuristic algorithm for solving constrained engineering optimization problems*. Engineering Applications of Artificial Intelligence, 80, 20–34.
