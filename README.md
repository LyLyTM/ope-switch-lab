# ope-switch-lab — đánh giá ngoài chính sách chỉ cần phủ target, qua chính sách thay thế

Mô phỏng/kiểm chứng chính xác bài báo **Yanxiao Zhao & Xiaolin Qin,
"Safe to Switch: Target-Covered Off-Policy Evaluation via Policy
Replacement"** (arXiv:2612.28655, nộp 17/12/2026). Đã đọc abstract và
toàn văn HTML Mục 1–6 (mô hình MDP phân tầng, Lemma 2.1 hiệu chỉnh an
toàn (2), lớp chính sách thay thế `T_{b,e}(λ)` (3), Lemma 2.2 trung
bình hậu tố đã hiệu chỉnh (4), Assumption 1/2, Algorithm 1 ridge
ngược + bán kính β (6), Theorem 3.1 (7), phân rã khe hở (10)–(11),
Proposition 5.1/5.2); chưa đọc phụ lục chứng minh/Lean, nên các phát
biểu về bài báo ghi rõ phạm vi đó.

Bài toán: ước lượng `J(e)` của chính sách đích `e` từ quỹ đạo đầy đủ
của logger `b` chưa biết, không cần xác suất logger. Ý tưởng cốt lõi:
cộng vào return đã ghi một phần `g = λΔ` của lợi thế thay action đã
rút bằng action đích tươi; nhãn đã hiệu chỉnh có trung bình đúng
bằng giá trị của một *chính sách thay thế* thật, nên hồi quy vẫn
realizable nếu mọi chính sách thay thế đều tuyến tính theo feature —
và sai số chỉ cần phủ occupancy của target `C_e`, không cần phủ mọi
chính sách.

Repo này dựng **phòng thí nghiệm MDP nhỏ chính xác tuyệt đối**
(thư viện chuẩn thuần, `fractions.Fraction` cho mọi đại lượng quần
thể):

- Occupancy, `C_e`, `C_all` (DP reach tối đa), `C_mix` trên lưới đỉnh
  hỗn hợp; chính sách thay thế `T_{b,e}(λ)`, `q^ρ`, lợi thế `Δ`,
  hiệu chỉnh an toàn `s_H(m,c)`.
- Kiểm chứng đẳng thức: Lemma 2.2 bằng liệt kê quỹ đạo (trung bình
  có điều kiện của hậu tố đã hiệu chỉnh = `q^ρ` tuyệt đối), phân rã
  khe hở (10), bất đẳng thức chi phối (11), ví dụ ba action Mục 2.1.
- Realizability tuyến tính chính xác: hạng span `q^π` mọi chính sách
  so với lớp thay thế (đỉnh λ), kiểm tra thuộc span bằng khử Gauss
  hữu tỉ, hai họ tách biệt kiểu Proposition 5.1/5.2 và một phản ví dụ
  target+logger realizable nhưng replacement không.
- Algorithm 1 dạng float (ridge ngược, khối độc lập, β theo (6)) cho
  Monte Carlo, cộng **phân phối lấy mẫu chính xác** của estimator ở
  `n` tí hon bằng liệt kê mọi dataset, baseline naive/IS/DR (biết
  logger)/FQE quần thể, và cận Theorem 3.1 (7) dạng số.

## Phát hiện chính (benchmark 15 bảng, ~70 giây)

- **Đẳng thức cốt lõi khớp tuyệt đối**: Lemma 2.2 sai 0/30 λ ngẫu
  nhiên × 3 tầng; phân rã (10) khớp từng phân số; ví dụ ba action
  tái lập nguyên văn — hiệu chỉnh `(1/2,0,0)` cho phân phối thay thế
  `(1/6,1/3,1/2)`, trung bình `2/3`, và phân phối này không phải hỗn
  hợp theo trạng thái `(1-t)b+te` (khối lượng hai action đầu khác
  nhau) đúng như bài báo nhấn mạnh. Lemma 2.1 sắc: tỉ số
  `|Δ-g|/(2c)` đạt đúng 1 trên lưới.
- **β của bài báo tắt hẳn cơ chế hiệu chỉnh ở mọi n thực tế**: với
  `H=3`, β≈74–86 cho `n=20..1000`/khối, nên `g=0` trong 100% lần
  chạy MC; estimator khi đó chỉ còn trung bình action đích ở gốc,
  bias −0,71/−0,27/−0,14/−0,12 tại `n=20/100/500/1000` (RMSE
  0,79/0,34/0,18/0,14). Thu nhỏ β còn 1% (β≈0,8) mở hiệu chỉnh và
  cắt RMSE còn 0,31/0,12/0,08 tại `n=100/500/1000`; β=0 (hiệu chỉnh
  đầy đủ, mất tính "an toàn") còn nhỉnh hơn chút ở `n` nhỏ. Nói cách
  khác hằng số trong (6) bảo thủ tới mức thuật toán được chứng nhận
  và thuật toán chạy tốt là hai chế độ khác nhau — bài báo có thừa
  nhận bán kính bảo thủ và quy tắc hiệu chuẩn thực nghiệm ở phụ lục.
- **Cận Theorem 3.1 rỗng ở quy mô thiên văn**: `H=3,d=2,B=1,C_e=4`
  cận (7) còn 20,9 tại `n=10^6`/khối (khoảng tầm thường là `H=3`),
  cần `n≈3,7×10^9`/khối cho ε=0,5 và `1,2×10^11` cho ε=0,1; với
  `C_e=16,28` là `1,7×10^10` và `5,3×10^11`. Trong khi đó MC đạt
  RMSE≈0,08 tại `n=1000`. Tỉ lệ `H^6` đúng tiệm cận nhưng hằng số
  khiến chứng nhận không dùng được để chọn `n`.
- **Phụ thuộc `sqrt(C_e)` hiện rõ trong thực nghiệm**: quét độ hiếm
  logger ε=0,5→0,02 (`C_e`=2,32→88,57) tại `n=200`, RMSE tăng
  0,079→0,521 và `RMSE/sqrt(C_e)` gần như hằng 0,052–0,055 — đúng
  dạng phụ thuộc coverage của định lý, dù hằng số thực tế nhỏ hơn
  cận chứng nhận nhiều bậc độ lớn. `C_e` đạt cực đại ở tầng giữa
  (state-action đích hiếm nhất), không phải ở gốc.
- **Target+logger realizable không đủ, kể cả khi `C_e` hữu hạn**:
  phản ví dụ chính xác `H=2,d=2` — `q^b=q^e=(1/2,1/2,1/2,1/2)` tuyến
  tính, `C_e=15`, nhưng một chính sách thay thế có
  `q=(7/10,7/10,1/2,1/2)` ngoài span feature. Cơ chế: lợi thế từng
  action đã rút có dấu trái nhau nên λ từng action đẩy giá trị ra
  ngoài đoạn `[v^b,v^e]` của nhánh. Đây là lý do Assumption 1 phải
  lượng hoá trên toàn bộ lớp thay thế.
- **Hai tách biệt tái lập dạng analogue chính xác**: họ biểu diễn
  `m` nhánh có `C_e=4`, `J(e)=u=3/8`, `J(b)=u+1/8=1/2`, `d=2` đủ cho
  mọi replacement (θ tường minh kiểm chứng λ ngẫu nhiên) trong khi
  hạng witness all-policy tại gốc đúng bằng `m` (3,4,6,8,12) — khớp
  Proposition 5.1. Họ phủ có `C_e=4`, `J(e)=3/8` cố định trong khi
  `C_mix=2/p` (4,8,32,128 tại `p=1/2,1/4,1/16,1/64`, vô hạn tại
  `p=0`), mọi giá trị chính sách đều realizable `d=3` nhưng Bellman
  completeness gãy (backup của hàm tuyến tính `(0,1/3,0,0)` ngoài
  span) — khớp Proposition 5.2. Lưu ý đây là analogue tự dựng theo
  mô tả Mục 5, không phải nguyên văn xây dựng phụ lục D.
- **Estimator ở n tí hon lệch hẳn về logger**: phân phối chính xác
  `H=2,n=1`/khối: `E[Ĵ]=0,176` so `J(e)=1,212`, RMSE 1,04, bias
  chiếm gần hết MSE; `n=2` mới lên 0,268. Ridge `V=I+Σψψᵀ` co rút
  mạnh khi khối nhỏ hơn chiều feature hiệu dụng — chế độ mà cận
  tiệm cận không mô tả.
- **So baseline**: tại `n=200`, Algorithm 1 (β×0,01, không biết
  logger) RMSE 0,20 thắng naive 0,55, IS 2,62 và DR oracle `q^e`
  0,74 (cả hai đều được biết xác suất logger); FQE quần thể chính
  xác tuyệt đối trên MDP tuyến tính này (1,7417) như kỳ vọng vì
  Bellman completeness giữ ở đây — điểm khác biệt của bài báo nằm ở
  họ mà completeness gãy.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 29 test, ~2 giây
python3 benchmarks/bench_ope_switch.py     # 15 bảng, ~70 giây
```

## Cấu trúc

- `ope_switch_lab/core.py` — MDP phân tầng chính xác, occupancy/
  coverage, replacement, Lemma 2.1/2.2, phân rã (10), realizability,
  hai họ tách biệt, Algorithm 1 + MC + phân phối chính xác n nhỏ.
- `ope_switch_lab/extra.py` — phản ví dụ target-only, cận Theorem
  3.1 + `n` cần theo cận, FQE quần thể, IS/DR biết logger.
- `tests/test_core.py` — 29 test đối chiếu đẳng thức chính xác.
- `benchmarks/bench_ope_switch.py` — 15 bảng số liệu trên.

## English summary

Exact small-MDP laboratory for Zhao & Qin's target-covered
off-policy evaluation via policy replacement (arXiv:2612.28655).
Population quantities are computed in exact rational arithmetic:
occupancies and coverage coefficients (`C_e`, `C_mix`, `C_all`),
replacement policies `T_{b,e}(λ)`, the safe correction `s_H`, Lemma
2.2's corrected-suffix identity and the eq. (10) gap decomposition
(both verified exactly), linear-realizability ranks, analogues of
the Proposition 5.1/5.2 separations (`C_e=4` with all-policy
dimension `m`; `C_e=4` with `C_mix=2/p`), and a counterexample where
target+logger realizability plus finite `C_e=15` still fails for a
replacement policy. Algorithm 1 is implemented for Monte Carlo and
its exact sampling distribution is enumerated for tiny block sizes.
Main findings: the paper's β radius (≈74–86 at `H=3`) disables all
corrections at practical `n` (shrinking β to 1% cuts RMSE roughly
in half); the Theorem 3.1 bound needs ~10^11 trajectories per block
for ε=0.1 while MC reaches RMSE≈0.08 at `n=1000`; empirical RMSE
scales as `sqrt(C_e)` with a near-constant ratio 0.052–0.055.
