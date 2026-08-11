# Báo cáo kết quả exhaustive tracing TurboVLA PyTorch

## 1. Kết luận

Baseline `libero_object_task0_ep0_step0_bf16` đã dump thành công một lần suy luận TurboVLA hoàn
chỉnh từ observation LIBERO thật. Kết quả không chỉ chứa output cuối mà bao phủ preprocessing,
BERT, DINOv3 cho hai camera, vision projection, sáu tầng vision-language interaction, state
projection, ba tầng action decoder, action MLP, denormalization và toàn bộ model weights.

Các kết quả chính:

- Cả ba trace đều hợp lệ: production, deterministic A và deterministic B.
- Mỗi trace có đúng `2,968` tensor, tổng payload tensor `2,471,371,555` byte (`2.302 GiB`).
- Coverage đạt `2,968 / 2,968`; không thiếu, không thừa và không trùng semantic key.
- Deterministic A và B giống nhau bit-for-bit: `2,968 PASS_EXACT`, không có first divergence.
- Production policy và exact-input production replay cho action giống tuyệt đối: max absolute
  error bằng `0.0` ở cả normalized action và environment action.
- Không có NaN. Có 24 record chứa `-inf` do attention masking; đây là giá trị có chủ đích và
  không lan sang softmax probabilities hoặc action output.
- Dump weights chứa `672` parameter tensors, tương ứng `216,073,239` phần tử; checkpoint được
  load với `strict=True`.
- Tất cả 14 completion gates PASS và test suite đạt `35 passed`.

Kết luận thực dụng: artifact này đủ điều kiện làm PyTorch reference cho việc tìm first divergence
khi đối chiếu với một implementation khác. Đối với parity xác định, nên dùng
`deterministic_bf16_run_a` làm reference chính.

## 2. Baseline được đo

| Thuộc tính | Giá trị |
|---|---|
| Baseline ID | `libero_object_task0_ep0_step0_bf16` |
| Task suite | `libero_object` |
| Task | `pick_up_the_alphabet_soup_and_place_it_in_the_basket` |
| Episode / step | `0 / 0` |
| Seed | `7` |
| Instruction | `pick up the alphabet soup and place it in the basket` |
| Precision | `bf16` |
| Device | CUDA, NVIDIA GeForce RTX 3050 6GB Laptop GPU |
| PyTorch / CUDA | `2.3.1+cu121` / `12.1` |
| Python | `3.10.20` |
| Checkpoint load | `strict=True`, 672 state tensors |
| Checkpoint SHA256 | `787c01bd8b328a5948b756aab92f8058a1e0802845a0e1f24506291b9cda59cf` |
| Config SHA256 | `42b9dc0c07b60e199ed0626e063462aba6b6924d5ede5ac6ffc7a90f16ec4b8c` |

Fixture được lấy từ một observation LIBERO thật, không phải random hoặc synthetic fixture. Hai
camera RGB có kích thước gốc `256 x 256 x 3`. Model input sau preprocessing có shape
`[1, 2, 3, 256, 256]`.

Tokenizer tạo chuỗi dài 14 vị trí, gồm 13 token có hiệu lực và một padding token:

```text
input_ids     = [101, 4060, 2039, 1996, 12440, 11350, 1998, 2173, 2009, 1999, 1996, 10810, 102, 0]
attention     = [1,   1,    1,    1,    1,     1,     1,    1,    1,    1,    1,    1,     1,   0]
position_ids  = [0,   0,    1,    2,    3,     4,     5,    6,    7,    8,    9,    10,    11,  0]
```

Robot state đầu vào và state sau normalization:

```text
raw = [-0.15644376, -0.00879616, 0.24219255, 3.14838171,
       -0.03539380, -0.15499404, 0.02083300, -0.02083300]

normalized = [-1.04745364, -0.28468090, -1.38001454, 0.51172042,
               0.20406464, -0.09039730, -0.42895481, 0.45219281]
```

Fixture validator xác nhận đủ 23 payload files, đúng shape, dtype, byte length và SHA256.

## 3. Ba trace đã dump

| Trace | Tensor | Tensor payload | Manifest |
|---|---:|---:|---|
| `production_bf16` | 2,968 | 2,471,371,555 byte | PASS |
| `deterministic_bf16_run_a` | 2,968 | 2,471,371,555 byte | PASS |
| `deterministic_bf16_run_b` | 2,968 | 2,471,371,555 byte | PASS |

Mỗi manifest dùng `trace_id` tăng dần theo execution order và định danh tensor bằng cặp
`(semantic_name, call_index)`. Vì vậy một implementation khác có thể so sánh theo semantic
identity rồi báo chính xác tensor đầu tiên lệch, thay vì phụ thuộc vào tên file hoặc thứ tự duyệt
dictionary.

### Coverage theo stage

Số liệu dưới đây lấy trực tiếp từ deterministic trace A; hai deterministic trace có cùng nội dung
và cả ba manifest có cùng tổng số tensor/payload.

| Stage | Tensor | Tỷ lệ tensor | Payload | Tỷ lệ payload |
|---|---:|---:|---:|---:|
| `vision` | 1,209 | 40.73% | 1,960.85 MiB | 83.20% |
| `interaction` | 738 | 24.87% | 296.50 MiB | 12.58% |
| `text` | 693 | 23.35% | 39.49 MiB | 1.68% |
| `action` | 250 | 8.42% | 19.42 MiB | 0.82% |
| `vision_projection` | 29 | 0.98% | 31.52 MiB | 1.34% |
| `state_projection` | 26 | 0.88% | 0.04 MiB | <0.01% |
| `input` | 13 | 0.44% | 7.50 MiB | 0.32% |
| `state` | 6 | 0.20% | 208 byte | <0.01% |
| `condition` | 4 | 0.13% | 1.56 MiB | 0.07% |
| **Tổng** | **2,968** | **100%** | **2,471,371,555 byte** | **100%** |

Vision là nguồn dung lượng lớn nhất. Riêng stage này chiếm `83.20%` payload vì attention của
DINOv3 lưu logits, scaled logits, shifted logits và probabilities cho cả 12 block của mỗi camera.
Các tensor đơn lớn nhất có shape `[1, 12, 261, 261]`; mỗi record BF16 kèm canonical F32 chiếm
`4,904,712` byte.

### Coverage theo cấu trúc model

- BERT: 660 tensor bên trong 12 transformer layers, cộng 33 tensor input/embedding/projection.
- DINOv3 view 0: 604 tensor.
- DINOv3 view 1: 604 tensor.
- Vision output chung sau hai view: 1 tensor.
- Sáu interaction layers: 738 tensor, tương đương 123 tensor/layer, gồm bidirectional
  cross-attention và text enhancer.
- Ba action decoder layers: 216 tensor, tương đương 72 tensor/layer; 34 tensor còn lại mô tả
  memory/query construction, MLP, `tanh`, normalized action và environment action.

Coverage validator đối chiếu spec sinh từ chính model config và trả về:

```text
expected = 2968
actual = 2968
missing = []
unexpected = []
duplicate_semantic_keys = []
status = PASS
```

## 4. Dtype, storage và mức tracing

### Source dtype

| Dtype khi tính toán | Tensor |
|---|---:|
| `torch.bfloat16` | 2,759 |
| `torch.float32` | 146 |
| `torch.bool` | 50 |
| `torch.int64` | 8 |
| `torch.uint8` | 5 |

Floating-point tensors có canonical little-endian F32 để implementation khác đọc dễ dàng. Với
tensor có source dtype BF16, native BF16 bits cũng được giữ lại để kiểm tra bit-exact. Token IDs và
position IDs được giữ ở int64; boolean masks và ảnh raw được lưu ở uint8, không bị ép sang float.

### Required trace level

| Level | Tensor |
|---|---:|
| `boundary` | 53 |
| `layer` | 130 |
| `op` | 952 |
| `exhaustive` | 1,833 |

`1,833` record exhaustive là các intermediate sâu cần để khoanh vùng sai lệch bên trong một phép
attention, LayerNorm hoặc MLP, không chỉ ở đầu ra block.

### Các operation xuất hiện nhiều nhất

| Operation | Số record |
|---|---:|
| `identity` | 378 |
| `add` | 316 |
| `matmul` | 291 |
| `multiply` | 197 |
| `linear` | 169 |
| `reshape` | 121 |
| `layer_norm` | 111 |
| `mean` / `variance` / `rsqrt` | 110 mỗi loại |
| `transpose` | 104 |
| `softmax` | 60 |

Các operation này cho thấy dump đã đi xuống mức phép toán toán học. Ví dụ LayerNorm không chỉ có
output mà còn có mean, variance và reciprocal square root; attention có Q/K/V, logits, scaling,
mask, shifted logits, exponent, sum và probabilities.

## 5. Kết quả deterministic replay

So sánh deterministic A với deterministic B trả về:

```text
PASS_EXACT = 2968
failures = 0
first_divergence = none
```

Điều này nghĩa là toàn bộ payload tensor, không chỉ action cuối, lặp lại chính xác trong hai lần
chạy deterministic độc lập. Hai action chunks cũng giống tuyệt đối và có shape `[1, 12, 7]`.

First normalized action của deterministic A/B:

```text
[0.03637695, -0.16015625, -0.00141907, -0.15429688,
 0.04736328, -0.00390625, 0.55078125]
```

First environment action sau denormalization/postprocessing:

```text
[0.03410339, -0.15014648, -0.00133038, 0.00138634,
 0.01776123, 0.00229982, 1.00000000]
```

Trên toàn action chunk deterministic:

| Output | Min | Max | Mean |
|---|---:|---:|---:|
| Normalized action | -1.000000 | 0.550781 | -0.241657 |
| Environment action | -1.000000 | 1.000000 | -0.207218 |

## 6. Production replay và cách hiểu đúng các phép so sánh

Gate `policy_vs_exact_*` so sánh production policy với exact-input replay trong cùng production
execution mode. Kết quả của cặp này là:

| So sánh | Max absolute error | Kết quả |
|---|---:|---|
| Normalized action | 0.0 | PASS |
| Environment action | 0.0 | PASS |
| First executed step | 0.0 | PASS |

Production trace và deterministic trace không phải cùng execution mode: deterministic run ép
deterministic algorithms và manual/eager attention backend. Vì vậy không nên đòi hai nhóm này
bit-exact. Khi đo trực tiếp các `.npy` đã dump:

| Production vs deterministic A | Max abs | Mean abs | Phần tử khác |
|---|---:|---:|---:|
| Normalized action | 0.01953125 | 0.00110215 | 59 / 84 |
| Environment action | 0.00366211 | 0.00073189 | 58 / 84 |

Đây không phải failure của deterministic gate. Nó phản ánh thay đổi số học do backend/setting khác
nhau. Đối với C++ parity hoặc regression test cần reproducibility, deterministic A là reference phù
hợp; production trace dùng để xác nhận đường đi của policy thật và exact-input replay.

## 7. NaN, infinity và numerical health

- Số record có NaN: `0`.
- Số record có infinity: `24`.
- Cả 24 trường hợp đều là structural `-inf` trong attention masking.

Cụ thể, mỗi một trong sáu interaction layers có bốn record chứa `-inf`:

1. visual-to-text cross-attention masked logits;
2. visual-to-text shifted logits trước softmax;
3. text-enhancer self-attention masked logits;
4. text-enhancer shifted logits trước softmax.

Tổng cộng có 210,432 phần tử `-inf` có chủ đích. Softmax probabilities và các tensor downstream
không có NaN/Inf bất thường. Vì vậy status gate `no_nan_inf` PASS: gate này loại trừ structural mask
values đã được phân loại, thay vì nhầm chúng là lỗi số học.

## 8. Weights và buffers dump

| Thuộc tính | Giá trị |
|---|---:|
| Parameter tensors | 672 |
| Persistent buffer tensors | 0 |
| Tổng parameter elements | 216,073,239 |
| Source dtype | 672 BF16 tensors |
| Payload weights | 1,297,002,102 byte |

Mỗi parameter có native BF16 payload, canonical F32 payload, shape/layout, thống kê và hai SHA256.
Tensor lớn nhất là BERT word embedding `[30522, 768]`, có 23,440,896 phần tử và tổng native +
canonical payload `140,645,376` byte. Các DINOv3 MLP up/down projection `[3072, 768]` hoặc
`[768, 3072]` là nhóm lớn tiếp theo, mỗi tensor có tổng payload `14,155,776` byte.

Checkpoint identity được khóa bởi checkpoint SHA256 và normalized config SHA256. Do đó một trace
tạo từ checkpoint/config khác không nên được coi là cùng baseline dù semantic names trùng nhau.

## 9. Kích thước artifact

| Thành phần | Dung lượng thực |
|---|---:|
| Ba trace directories | 7,432,102,628 byte |
| Weights | 1,297,002,102 byte |
| Fixture | 5,516,409 byte |
| Validation reports | 4,168,996 byte |
| Unarchived baseline (`actual_bytes`) | 8,738,802,045 byte |
| Archive `.tar.zst` | 4,583,940,235 byte |
| Tổng có tính archive | 13,322,753,891 byte |

Archive checksum:

```text
bf03597d5b85158fa5a2ce35543a32f3cc1bae14c608852ae9e675e3fd969005
```

Runtime artifact nằm tại:

```text
outputs/pytorch_reference_baselines/libero_object_task0_ep0_step0_bf16/
```

Thư mục này được Git ignore vì kích thước lớn. Report trong repository chỉ ghi lại kết quả và
identity; tensor payload đầy đủ vẫn nằm trong local artifact/archive.

## 10. Completion gates và tests

Tất cả 14 gates trong `baseline_status.json` đều bằng `true`:

- real fixture captured;
- fixture validation;
- strict checkpoint load;
- policy vs exact normalized action;
- policy vs exact environment action;
- production manifest;
- deterministic A manifest;
- deterministic B manifest;
- deterministic A/B trace comparison;
- exhaustive coverage;
- weights manifest;
- no unexpected NaN/Inf;
- tests;
- archive creation.

Full repository test result:

```text
35 passed, 1 warning
```

Warning còn lại là deprecation warning từ namespace `timm.models.layers`; nó không làm thay đổi
trace hoặc action.

## 11. Cách dùng kết quả cho parity/debug

Thứ tự khuyến nghị khi đối chiếu implementation khác:

1. Xác nhận checkpoint SHA256 và config SHA256.
2. Đọc exact inputs từ `fixture/exact_inputs/`, không chạy lại preprocessing theo cách tùy ý.
3. Dùng `traces/deterministic_bf16_run_a/forward_000000_rank_0` làm reference.
4. Match tensor bằng `(semantic_name, call_index)`.
5. So sánh shape, layout và dtype trước khi so sánh giá trị.
6. Duyệt theo `trace_id` để tìm first divergence.
7. Với integer/mask dùng exact comparison; với floating point dùng tolerance được khai báo rõ.
8. Phân loại structural `-inf` ở masked logits riêng khỏi NaN/Inf bất thường.
9. Chỉ so sánh action sau khi tất cả upstream tensor trước đó đã qua parity.

## 12. Giới hạn của kết quả

- Baseline chỉ đại diện cho một task, một episode, một step và seed 7; nó không chứng minh coverage
  hành vi cho mọi observation LIBERO.
- Artifact đo trên RTX 3050 Laptop GPU, không phải RTX 4090.
- Exact reproducibility đã được chứng minh giữa hai deterministic runs trong environment đã ghi;
  backend hoặc version khác có thể cần tolerance thay vì bit-exact.
- Production và deterministic modes có sai khác số học nhỏ như đã định lượng ở mục 6.
- Archive lớn không được đẩy lên GitHub; cần bảo quản file `.tar.zst` cùng checksum ở trên nếu muốn
  tái sử dụng baseline lâu dài.

Các giới hạn này không làm invalid kết quả dump hiện tại, nhưng phải được giữ nguyên khi diễn giải
baseline như một reference case thay vì bằng chứng tổng quát cho mọi input hoặc hardware.
