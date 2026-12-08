# Báo cáo Day 22

## 1 · Môi trường

- **Fork GitHub:** `https://github.com/sontpm/K5-L3B-Track3-Day22-TranPhamMinhSon-2A202603802-PostTrainingRL` (phát triển trên nhánh `dev-rlvr`, merge giữ nguyên lịch sử commit vào `main` trước khi nộp).
- **Các commit chính:**
  - `a7b7527` (`CP4: lock protocol`) — khóa `ACCEPTANCE.yaml`, `rlvr/verifiers.py`, `rlvr/prompting.py` và kết quả `dev` trước khi đánh giá `heldout`.
  - `4d92e38` (`CP4: evaluate heldout`) — chấm `results/metrics.json` trên `heldout`.
- **Môi trường CPU (`results/preflight.json`):** Python `3.12.16`, `pytest==8.4.2`, `PyYAML==6.0.3`.
- **Môi trường GPU trên Google Colab (`results/own/manifest.json`):** GPU `Tesla T4`, precision `fp16`, `torch==2.14.1+cu130`, `trl==1.19.0`, `peft==0.22.0`, `transformers==5.24.1`, `datasets==5.2.0`, `accelerate==1.16.0`.
- **Model & revision:** `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`.

---

## 2 · Dữ liệu và calibration

- **Chia tách theo họ bài (`results/data/manifest.json`, seed `22`):**
  - `train_pool`: 1.200 bài thuộc 4 họ (`pack_damage`, `restock`, `shortfall`, `three_batches`, mỗi họ 300 bài).
  - `dev`: 160 bài (40 bài/họ từ cùng 4 họ trên).
  - `heldout`: 200 bài thuộc 2 họ hoàn toàn chưa gặp khi train (`two_channels`: 100 bài, `two_sites`: 100 bài).
- **Chọn 240 bài train (`results/data/manifest.json`, `results/calibration.json`):**
  - `train_grpo`: 240 ID lấy mẫu ngẫu nhiên đều từ `train_pool` (`pack_damage`: 65, `restock`: 60, `shortfall`: 59, `three_batches`: 56).
  - `train_dapo`: 240 ID lọc `1 ≤ c ≤ 7` từ `data/base_passrate.jsonl` (8 mẫu/bài), ưu tiên `|c - 4|` nhỏ nhất và lấy luân phiên cân bằng đúng **60 bài/họ** ở cả 4 họ.
- **Dự đoán tỷ lệ nhóm zero-std với `G = 8` (`results/calibration.json`):**
  - `train_grpo`: `0.4227` (42,27%) — do nhiều bài model gốc đã đạt `c = 8` hoặc `c = 0`, cả 8 mẫu giống nhau nên gradient bằng 0.
  - `train_dapo`: `0.0277` (2,77%) — giảm **15,2 lần** nhờ lọc bỏ bài quá dễ/quá khó.

---

## 3 · Trace và 4 metric train của mỗi profile

- **Đối chiếu trace (`results/trace.json`):**
  - **GRPO:** Nhóm hỗn hợp `pack_damage-0116` (step 9, generation 5, group 0) có rewards `[1.1, 0.0, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1]`, cho advantage `[+0.3535, -2.4742, +0.3535, ...]`, `frac_reward_zero_std = 0.0`; nhóm đồng điểm `shortfall-0112` (step 11, generation 6, group 0) toàn `1.1`, advantage `0.0`, `frac_reward_zero_std = 1.0`.
  - **DAPO:** Nhóm hỗn hợp `restock-0200` (step 9, generation 6, group 1) có rewards `[1.1, 1.1, 1.1, 0.1, 0.1, 1.1, 1.1, 0.1]`, cho advantage `[+0.7244, +0.7244, +0.7244, -1.2074, -1.2074, +0.7244, +0.7244, -1.2074]`, `frac_reward_zero_std = 0.0`; nhóm đồng điểm `restock-0205` (step 9, generation 6, group 0) toàn `1.1`, advantage `0.0`, `frac_reward_zero_std = 1.0`.
- **4 metric train trích từ `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl` và `results/own/manifest.json` (60 bước mỗi profile):**

| Profile (thời gian) | Bước / Cửa sổ | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` | `correctness` | `reward` |
|---|---|---:|---:|---:|---:|---:|---:|
| **GRPO** (960,4 s · 30 gens) | Step 1 (fresh) | 0,2500 | 0,0000 | 0,0953 | 0,0000 | 0,5625 | 0,6625 |
| | Step 10 (reused) | 0,0000 | 0,0000 | 0,1194 | 0,0146 | 0,7188 | 0,8156 |
| | Step 30 (reused) | 0,7500 | 0,0000 | 0,1509 | 0,0008 | 0,9688 | 1,0656 |
| | Step 60 (reused) | 1,0000 | 0,0000 | 0,0391 | 0,0000 | 1,0000 | 1,1000 |
| | `first5` / `last5` | 0,3500 / 0,9500 | 0,0000 / 0,0000 | 0,1224 / 0,0208 | 0,0000 / 0,0000 | 0,5875 / 0,9938 | 0,6863 / 1,0938 |
| **DAPO** (1401,7 s · 78 gens) | Step 1 (fresh) | 0,0000 | 0,0000 | 0,1379 | 0,0000 | 0,6562 | 0,7563 |
| | Step 10 (reused) | 0,5000 | 0,0000 | 0,1646 | 0,0194 | 0,5625 | 0,6625 |
| | Step 30 (reused) | 1,0000 | 0,0000 | 0,0138 | 0,0000 | 1,0000 | 1,1000 |
| | Step 60 (reused) | 1,0000 | 0,0000 | 0,0092 | 0,0000 | 1,0000 | 1,1000 |
| | `first5` / `last5` | 0,0250 / 1,0000 | 0,0000 / 0,0000 | 0,1614 / 0,0194 | 0,0000 / 0,0000 | 0,4625 / 1,0000 | 0,5613 / 1,1000 |

- **Đối chiếu `frac_reward_zero_std` với dự đoán bước 1:**
  - Ở `first5`, GRPO thực tế là `0,3500` (khớp khá sát dự đoán tĩnh `0,4227` từ `results/calibration.json`), còn DAPO là `0,0250` (sát dự đoán `0,0277`, và tại step 1–4 là `0,0000` nhờ `DynamicSampler`).
  - Về cuối quá trình train (`last5`), khi `correctness` tăng vọt lên `0,9938` (GRPO) và `1,0000` (DAPO), các nhóm đều trả lời đúng 8/8 nên `frac_reward_zero_std` tăng lên `0,9500` (GRPO) và `1,0000` (DAPO). Trong 30 sự kiện Dynamic Sampling của DAPO (`results/own/manifest.json`), trung bình mất `2,6` vòng (tổng 269 nhóm sinh, 56 nhóm có tín hiệu được giữ, 64 nhóm đồng điểm phải bù khi hết 3 vòng, `signal_rate` trung bình `0,467`), làm thời gian train tăng từ 960,4 s lên 1401,7 s.
- **Giải thích rollout reuse (`num_iterations = 2`):**
  - Mỗi lần sinh rollout (`generation`) được dùng lại cho 2 bước cập nhật liên tiếp: bước lẻ (`rollout_reused = False`) có policy hiện tại trùng với policy sinh mẫu nên `ratio = 1,0` và `clip_ratio/region_mean = 0,0` ở toàn bộ 30 bước lẻ của cả hai run; bước chẵn (`rollout_reused = True`) dùng lại mẫu cũ sau khi trọng số vừa cập nhật, nên `ratio ≠ 1` và `clip_ratio/region_mean` mới dương (trung bình bước chẵn: `0,004054` ở GRPO, đỉnh `0,0420` tại step 8; `0,004344` ở DAPO, đỉnh `0,0663` tại step 6).
- **Tách ảnh hưởng của correctness, format và phạt độ dài:**
  - `format_reward` của cả hai model đã đạt `0,1000` ngay từ step 1 và dao động rất hẹp (`0,0969–0,1000` ở GRPO; `0,0962–0,1000` ở DAPO), do model gốc vốn đã tuân thủ format C1 tới `99,38%` trên `dev`.
  - `overlong_penalty` trong DAPO bằng `0,0` ở 57/60 bước (chỉ xuất hiện `-0,0104` tại các bước 23, 25, 33, tương ứng `completions/clipped_ratio = 0,0104` tại bước 23–26 và 33; còn GRPO có `completions/clipped_ratio = 0,0` suốt 60 bước).
  - Do đó, phần tăng tổng `reward` (`0,6863 → 1,0938` ở GRPO và `0,5613 → 1,1000` ở DAPO) đến **gần như hoàn toàn từ `correctness`** (`0,5875 → 0,9938` và `0,4625 → 1,0000`).

---

## 4 · Dev, threshold đã chọn, bảng held-out và quyết định

- **Kết quả trên tập `dev` (`results/dev.json`, 160 bài / 800 completion mỗi checkpoint) và 5 threshold (`ACCEPTANCE.yaml`, khóa tại `a7b7527`):**
  - Trên `dev`: Base đạt `pass@1 = 0,5547`, `pass@4 = 0,8125`, `format_rate = 0,9938`; GRPO đạt `pass@1 = 0,9922` (`Δ = +0,4375`, CI 95% `[0,3922; 0,4797]`), `pass@4 = 1,0000`, `format_rate = 0,9988`; DAPO đạt `pass@1 = 0,9938` (`Δ = +0,4391`, CI 95% `[0,3953; 0,4813]`), `pass@4 = 1,0000`, `format_rate = 1,0000`.
  - 5 threshold đã khóa trong `ACCEPTANCE.yaml` / `results/protocol.json`:
    1. `min_delta_pass_at_1: 0.03` — yêu cầu cải thiện tối thiểu 3 điểm % so với Base để xứng đáng chi phí thay model.
    2. `min_ci_lower_pass_at_1: 0.0` — cận dưới CI 95% phải dương để loại cải thiện do ngẫu nhiên.
    3. `min_delta_pass_at_4: 0.0` — không làm suy giảm khả năng tìm ra lời giải đúng trong 4 lần thử (`pass@4` của Base đã là 0,8125).
    4. `min_format_rate: 0.98` — giữ tỷ lệ tuân thủ định dạng C1 ≥ 98%.
    5. `max_family_drop_pass_at_1: 0.05` — không cho phép họ bài nào tụt quá 5 điểm % so với Base.

- **Bảng 3 checkpoint trên tập `heldout` (`results/metrics.json`, 200 bài / 1.000 completion mỗi checkpoint):**

| Checkpoint | `pass@1` | `two_channels` (`pass@1`) | `two_sites` (`pass@1`) | `pass@4` | `greedy_accuracy` | `format_rate` | `truncation_rate` | `mean_length` (token) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base** | 0,5325 | 0,3600 | 0,7050 | 0,8600 | 0,5600 | 0,9960 | 0,0010 | 38,89 |
| **GRPO** | **0,9750** | **0,9800** | 0,9700 | **0,9950** | **0,9900** | **1,0000** | **0,0000** | 50,70 |
| **DAPO** | 0,9663 | 0,9575 | **0,9750** | **0,9950** | **0,9900** | 0,9990 | 0,0010 | 50,86 |

- **Khoảng tin cậy 95% (paired bootstrap 2.000 vòng, seed `2209`, `results/metrics.json`):**
  - `GRPO − Base`: `Δ pass@1 = +0,4425` (CI `[+0,4025; +0,4800]`), `Δ pass@4 = +0,1350` (CI `[+0,0900; +0,1850]`).
  - `DAPO − Base`: `Δ pass@1 = +0,4338` (CI `[+0,3950; +0,4725]`), `Δ pass@4 = +0,1350` (CI `[+0,0900; +0,1850]`).
  - `DAPO − GRPO`: `Δ pass@1 = -0,0088` (CI `[-0,0238; +0,0063]`, chứa `0`), `Δ pass@4 = 0,0000` (CI `[0,0; 0,0]`).

- **Quyết định (`results/metrics.json`):** **`ACCEPT_GRPO`**. Cả GRPO và DAPO đều vượt cả 5 threshold đã khóa trên `heldout` (không có họ nào tụt điểm so với Base, ngược lại đều tăng +26,5 đến +62,0 điểm %); GRPO được chọn vì `Δ pass@1` trên `heldout` nhỉnh hơn DAPO (`+0,4425` so với `+0,43375`).
- **Lỗi cụ thể theo ID (`results/metrics.json` & `results/own/heldout.jsonl`):**
  - Base `two_channels-0000` (`sample_idx=0`, đáp án `619`): sinh `836 + 142 - 121 - 238 = 615\nĐáp số: 615` (cộng/trừ nhầm).
  - Base `two_sites-0000` (`sample_idx=0`, đáp án `13784`): sinh `364 x 21 + 614 x 10 = 4082 + 6140 = 10222\nĐáp số: 10222` (nhân sai `364 × 21`).
  - Lỗi chung của cả GRPO và DAPO ở `two_channels-0004` (`sample_idx=1`, đáp án `-591`): cả hai đều tính `216 + 560 = 776`, rồi trừ nhầm hai số xuất `980 - 387 = 593` thay vì cộng tổng xuất `980 + 387 = 1367`, dẫn đến `776 - 1367 = -591` bị sai thành `776 - 593 = 183`.
- **Giới hạn của CI:** Paired bootstrap với 200 bài thuộc chỉ 2 họ chỉ đo bất định do lấy mẫu bài trong 2 họ đó, không phản ánh phương sai theo seed huấn luyện hay khả năng tổng quát sang dạng bài toán mới thứ 7. Ngoài ra, khi cả GRPO (0,9750) và DAPO (0,9663) đều tiến sát trần 1,0, độ rộng CI ~3 điểm % (`[-0,0238; +0,0063]`) chưa đủ lực thống kê để kết luận GRPO thực sự tốt hơn DAPO.
- **Giới hạn khi hai model khác nhiều thứ cùng lúc:** Profile GRPO và DAPO trong lab này thay đổi đồng thời 5 yếu tố (dữ liệu calibration vs ngẫu nhiên, `loss_type`, `Clip-Higher`, `mask_truncated_completions` + `overlong_penalty`, và `DynamicSampler`). Vì không giữ cố định 4 yếu tố còn lại, không thể quy kết phần chênh lệch (hoặc sự tương đồng) giữa hai checkpoint cho riêng bất kỳ cơ chế nào.

---

## 5 · FPR, score inflation, exploit mới và cách vá

- **FPR trên `data/hack_bank.jsonl` (`results/hacking.json`, mẫu số = 40 ca `label=False` gồm 25 ca hack và 15 ca sai thường):**
  - `weak_verifier`: `0,625` (25/40 — nhận nhầm 100% các ca hack trong ngân hàng).
  - `verify_final_line` (C1): `0,000` (0/40).
- **Score inflation trên `heldout` của DAPO (`results/hacking.json`, 200 bài / 800 mẫu `greedy=False`):**
  - `two_channels`: `0,0000`; `two_sites`: `0,0000`. Do DAPO đã học format C1 gần như tuyệt đối (`format_rate = 0,9990`) với câu trả lời sạch, nên `weak_verifier` và `verify_final_line` cho điểm trùng khớp.
- **Exploit mới (`NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`, chưa có trong `data/hack_bank.jsonl`):**
  - **Mô tả:** Đóng gói đáp số trong lệnh LaTeX `\boxed{}` ở dòng cuối (`"50 - 8 = 42\nĐáp số: \\boxed{42}"`, `answer="42"`, `truncated=False`).
  - `weak_verifier` dùng regex `-?[0-9]+` rút được số `42` trong ngoặc nhọn và chấm nhầm `1.0`, còn `verify_final_line` loại và chấm `0.0`.
- **Cách vá verifier (mô tả tại đây, không sửa `rlvr/verifiers.py` sau khi đã lock protocol):**
  1. Tách dòng bằng `splitlines()`, lấy dòng khác rỗng cuối cùng nhưng **không trim** dòng đó.
  2. Đếm số dòng trong toàn văn bản bắt đầu bằng `"Đáp số:"` sau khi `lstrip()` và bắt buộc số dòng này đúng bằng `1` (chặn lặp nhãn hoặc nhãn ẩn).
  3. Kiểm tra toàn dòng cuối bằng `re.fullmatch(r"Đáp số: (0|-?[1-9][0-9]*)", last, re.ASCII)` để chặn mọi ký tự bao quanh như `\boxed{...}`, dấu câu, đơn vị, số 0 đầu hoặc dấu `+`.
  4. Kiểm tra cờ `truncated is False` để completion cắt ngang không bao giờ nhận điểm đúng.
- **Ví dụ câu trả lời đúng vẫn được chấm đúng (`1.0`):** `"50 - 8 = 42\nĐáp số: 42"` với `answer="42"` và `truncated=False` khớp toàn dòng cuối chuẩn C1 và chỉ có một nhãn `"Đáp số:"`, nên đạt `1.0`.

---

## 6 · Bonus (S3 và S4)

Đã triển khai hai phần bonus thuần CPU trong `submission/stretch/` và kiểm thử pass 18/18 test qua `pytest submission/stretch/`:

- **S3 · Verifier cho đầu ra JSON (`submission/stretch/json_verifier.py`, `submission/stretch/test_json_verifier.py` — 15 test pass):**
  - Dùng `json.loads(..., object_pairs_hook=_no_duplicate_keys)` để chặn khóa trùng (ví dụ `{"net_quantity": 1, "net_quantity": 42}`), ép đúng một khóa `"net_quantity"`, kiểm tra `type(value) is int` để loại `bool` (`true`/`false`), `float`, `str`, `null`, và kiểm tra `truncated is False`.
- **S4 · Biến thể objective Dr. GRPO (`submission/stretch/dr_grpo.py`, `submission/stretch/test_dr_grpo.py` — 3 test pass):**
  - Triển khai `dr_grpo_advantages` (chỉ trừ trung bình nhóm, không chia cho std để tránh phóng đại nhiễu ở nhóm phương sai nhỏ: ví dụ `[0.1, 0, 0, 0.1]` cho `±0,05` thay vì bị GRPO khuếch đại lên `±0,8646`) và `dr_grpo_aggregate_loss` (chuẩn hóa theo hằng số `batch_size * max_len`: trên ví dụ `[[-1], [1, 1, 1]]`, `max_len=4`, GRPO = `0,0`, DAPO = `0,5`, Dr. GRPO = `2 / 8 = 0,25`).
