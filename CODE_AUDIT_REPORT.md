# SparseTriton 코드 감사 보고서

> 작성일: 2026-06-12
> 대상: `main` 브랜치 (commit `2cf8dbe`)
> 방법: 전체 소스(~6,500줄) 정독 + 실제 GPU(AMD Radeon AI PRO R9700, ROCm 7.2, torch 2.12, triton 3.7)에서 의심 지점 재현 실행
> 기준 실행 결과: `tests/test_sparse_conv.py` **20/20 통과**, 전체 스위트 134 통과 / 4 실패(spconv 비교 테스트 — 이 머신에서 spconv CUDA 빌드가 동작하지 않는 환경 문제로, SparseTriton 자체 결함 아님)

핵심 conv 경로(forward/backward, submanifold, transposed)는 dense 레퍼런스와 일치하며 소규모에서는 견고합니다. 그러나 **실행으로 재현된 Critical 버그 5건**, 대규모 사용 시 터질 수 있는 **정확성 리스크 다수**, 그리고 공개 라이브러리로서 필요한 인프라 공백(LICENSE, CI, 문서 일치성)이 있습니다.

---

## 1. Critical — 실행으로 재현 확인된 버그

### 1.1 SparsePooling 좌표 계산 오류 (음수 좌표 + 잘못된 출력) ⚠️ 최우선

`sparsetriton/nn/functional/spatial.py:122`

```python
out_spatial = (spatial_coords + padding - kernel_size // 2) // stride
```

`- kernel_size // 2` 항 때문에 윈도우 매핑이 틀어집니다. 재현 (2×2×2 블록, k=2, s=2, p=0 → 정답은 출력 1개 복셀, 값 8):

```
out coords:
 tensor([[-1, -1,  0,  0],     ← 배치 인덱스까지 -1로 오염
        [-1, -1, -1,  0],
        [-1, -1, -1, -1],
        [ 0,  0,  0,  0]], dtype=torch.int16)
out feats: [[4.], [6.], [7.], [8.]]   ← 정답: [[8.]] 하나
```

복합 원인:
1. 매핑 공식이 `floor((coord + padding) / stride)` (corner-anchored)가 아니라 center-anchored로 섞여 있어 경계 복셀이 음수 출력 좌표로 감.
2. 음수 좌표가 `flatten_coord()`(`utils/hash.py:49`)의 16-bit 시프트 패킹에서 부호 확장으로 상위 필드(배치 인덱스 포함)를 오염시킴.
3. `mask_spatial_range` 등 범위 필터가 풀링 경로에는 전혀 적용되지 않음.

추가로 같은 함수에서 `new_spatial_shape` 계산(`spatial.py:114`)이 `stride is None` 기본값 처리(`spatial.py:116`)**보다 먼저** 실행되어, `stride=None`으로 호출하면 `TypeError`가 납니다.

**현재 테스트가 이 버그를 못 잡는 이유**: `test_pooling.py`, `test_nn_functional.py`의 풀링 테스트는 `isinstance(out, SparseTensor)`와 shape만 확인하고 값/좌표를 dense 레퍼런스와 비교하지 않습니다.

**권장 수정**: 매핑을 `(coord + padding) // stride`로 교정(필요 시 `F.max_pool3d`와 정의 일치 확인), 음수/범위 밖 좌표 필터 추가, dense `max_pool3d`/`avg_pool3d` 대비 값 비교 테스트 추가.

### 1.2 `SparseBatchNorm.reset_parameters()` 즉시 크래시

`sparsetriton/nn/modules/norm.py:89-90`

```python
self.weight.data.ones_()   # AttributeError: 'Tensor' object has no attribute 'ones_'
self.bias.data.zeros_()    # 'zeros_'도 없음 (zero_가 맞음)
```

실행 확인: `AttributeError` 발생. `fill_(1)` / `zero_()`로 수정 필요.

### 1.3 fp16 입력에서 `sparse_batch_norm` 크래시

`sparsetriton/nn/functional/norm.py:77` — `sum_feats = torch.zeros(..., device=device)`가 dtype 미지정(fp32)이라 fp16 feature를 `index_add_`할 때:

```
RuntimeError: index_add_(): self (Float) and source (Half) must have the same scalar type
```

라이브러리 전반이 fp16을 1급으로 다루는데(테스트/conftest 모두 half 사용) BN만 fp16에서 죽습니다. 통계는 fp32로 누적하되 입출력 dtype을 보존하는 방식 권장.

### 1.4 `track_running_stats=False` + eval 모드 크래시

`SparseBatchNorm(C, track_running_stats=False).eval()` 호출 시 `running_mean=None`이 그대로 내려가 `TypeError: unsupported operand ... 'NoneType'`. PyTorch BatchNorm 의미론(러닝 통계 없으면 eval에서도 배치 통계 사용)을 따라야 합니다. (`norm.py:96-121` + `functional/norm.py:95-101`)

### 1.5 `SparseTensor.__add__` — 좌표 불일치 시 조용히 잘못된 결과

`sparsetriton/tensor.py:373-376` — 좌표가 다른 두 SparseTensor를 더해도 에러 없이 feature를 행 단위로 더해버립니다(실행 확인: 좌표가 다른데도 성공). 주석에 "assume both have the same coordinates"라고 적혀 있지만 **검증이 없습니다**. residual 연결에서 좌표 순서가 다르면 디버깅 불가능한 오답이 됩니다.

특히 §2.4의 비결정적 좌표 순서와 결합하면 `SparseResBlock(stride>1)`은 main/shortcut 경로의 좌표 순서가 서로 달라져 **구조적으로 잘못된 덧셈**이 됩니다 (`nn/modules/blocks.py:103-119`).

**권장**: 최소한 `coords` 동일성 assert (디버그 모드라도), 장기적으로는 좌표 합집합 기반 덧셈 구현.

### 1.6 Python 3.9 비호환 — 선언된 최소 버전에서 import 실패

`pyproject.toml`은 `requires-python = ">=3.9"`인데 `sparsetriton/nn/functional/norm.py:22-27`이 `torch.Tensor | None` (PEP 604, **3.10+**) 문법을 사용합니다. Python 3.9에서는 `sparsetriton` import 자체가 `TypeError`로 실패합니다. `Optional[...]`로 바꾸거나 최소 버전을 3.10으로 올려야 합니다.

---

## 2. 정확성 리스크 — 코드 분석으로 식별 (대규모/엣지 케이스에서 발현)

### 2.1 해시 테이블이 좌표 대신 31-bit 해시를 키로 저장 → 충돌 시 오답

`utils/hash.py:240` (`build_hash_table_kernel`), `kmap.py:79` (`filter_unique_kernel`) 모두 `hash_coords_kernel2()`의 31-bit 값을 키로 저장합니다. 서로 다른 두 좌표의 키가 충돌하고 프로브 경로가 겹치면:

- **조회 시**: 다른 좌표의 인덱스를 반환 → 잘못된 이웃으로 conv 계산 (조용한 오답)
- **`filter_unique_kernel`에서**: 새 좌표가 중복으로 오인되어 출력 좌표가 **누락**

프로브 해시(`hash_coords_kernel`)와 키 해시가 분리되어 있어 확률은 낮지만 0이 아니고, nnz 수십만~수백만의 point cloud 워크로드에서는 누적 실행 횟수가 커서 tail risk가 실재합니다. spconv/torchsparse가 64-bit 패킹 좌표 전체를 키로 쓰는 이유입니다.

**권장**: `flatten_coords_kernel`(이미 존재, `hash.py:156`)의 64-bit 패킹 좌표를 키로 저장 (테이블 키를 int64로). 충돌 클래스 자체가 소멸합니다.

### 2.2 프로브 한도 초과 시 무감지 실패

- `build_hash_table_kernel` (`hash.py:245`): 128번 프로브 실패 시 좌표가 **삽입되지 않은 채 조용히 종료** → 이후 query가 -1 반환 → 해당 이웃 기여가 conv에서 조용히 빠짐.
- `filter_unique_kernel` (`kmap.py:84`): 1024 스텝 초과 시 신규 좌표가 unique로 마킹되지 않아 출력 좌표 누락.

load factor 1/1.5≈0.67 (`h_tbl_factor=1.5`)에 약한 프로브 해시(§3.3)가 겹치면 클러스터링으로 실제 발생 가능합니다. **권장**: 삽입 실패 카운터(atomic)를 두고 0이 아니면 테이블 확장 후 재시도하거나 명시적 에러.

### 2.3 설정값 `h_tbl_max_probe_n`이 커널에 반영되지 않음 (데드 노브)

`config.py`의 `set_h_table_max_p()`는 존재하고 `hash.py:20`에서 `get_h_table_max_p`를 import까지 하지만 **어디서도 사용되지 않습니다**. 모든 커널은 `max_probe_step=128` 하드코딩. 사용자가 설정을 바꿔도 아무 일도 일어나지 않는 API는 신뢰를 깎습니다. 연결하거나 제거해야 합니다.

### 2.4 출력 좌표 순서가 비결정적

`filter_unique_kernel`은 `atomic_cas` 경쟁의 승자가 "최초 발견자"가 되므로, 중복 좌표가 여러 위치에서 생성되는 경우 실행마다 출력 좌표 **순서**가 달라질 수 있습니다 (`_build_out_coords_normal`/`_transposed`). 집합은 같지만:

- 재현성(deterministic training) 보장 불가
- §1.5와 결합 시 두 conv 결과의 행 정렬이 어긋남
- 정렬되지 않은 좌표는 GEMM gather의 메모리 지역성도 해침

**권장**: 출력 좌표를 flatten 키 기준으로 정렬(또는 최소한 옵션 제공). spconv도 정렬된 좌표를 출력합니다.

### 2.5 `implicit_gemm_bwd_weight_kernel`의 경계 검사 불일치

`implicit_hashfly_gemm.py:308`:

```python
valid_mask = (in_indices != -1) & mask_n & (curr_x >= 0) & (curr_y >= 0) & (curr_z >= 0)
```

forward(`:127`)와 bwd_feat(`:213`)에는 있는 **상한 검사**(`curr_x < spatial_shape_x` 등)가 weight backward에만 없습니다. 해시 오탐과 결합될 때만 발현되는 미세 불일치지만, 세 커널의 valid 조건은 반드시 동일해야 합니다.

### 2.6 fp16 `atomic_add`로 gradient 누적

backward 커널들(`implicit_precomputed_gemm.py:177,230`, `implicit_hashfly_gemm.py:237,328`)이 `acc.to(d_out_ptr.dtype.element_ty)` 후 atomic_add 합니다. fp16 학습 시 `d_weights`는 전체 N에 걸쳐 fp16 원자 누적이 되어 오차가 큽니다(테스트도 이 때문에 atol=5e-2를 쓰고 있음). **권장**: grad 버퍼는 fp32로 할당·누적 후 마지막에 캐스팅. (현 테스트 허용오차가 5%라는 것 자체가 신호입니다.)

### 2.7 BatchNorm 의미론 — 학습은 per-sample, 추론은 global

`functional/norm.py`는 학습 시 **배치 샘플별**(batch index별) 평균/분산으로 정규화하고, 러닝 통계는 `mean.mean(0)`/`var.mean(0)`로 샘플 단순 평균하여 갱신합니다. 문제:

1. 추론 시에는 글로벌 러닝 통계로 정규화 → **train/eval 정규화 방식이 다름** (분포가 샘플 간 상이하면 성능 저하)
2. `var.mean(0)`은 샘플 간 평균 차이를 무시해 전역 분산을 과소평가
3. 포인트 수가 다른 샘플을 동일 가중치로 평균
4. 표준 BN(spconv/MinkowskiEngine은 전체 포인트에 대한 `BatchNorm1d`)과 호환되지 않아 모델 포팅 시 결과가 달라짐

의도된 설계라면 README/독스트링에 명확한 수식과 함께 차이를 문서화하고, 표준 호환 모드(전체 포인트 통계)를 기본값으로 제공하는 것을 권장합니다.

### 2.8 int16 좌표 오버플로 가드 부재

기본 `coords_dtype=torch.int16`에서:
- `key_coords[:, 1:] *= s` (`conv.py:141`, transposed) 및 커널 내 `x * lookup_stride`가 int16 범위(±32767)를 넘으면 조용히 래핑
- `flatten_coord`는 16-bit 필드 가정이라 음수/65535 초과 좌표에서 오염 (§1.1에서 실증)

**권장**: SparseTensor 생성 시 또는 conv 진입 시 좌표 범위 assert (저비용), 한계 초과 시 int32 권고 에러 메시지.

### 2.9 기타 정확성 관련

- `sparse_conv3d`에서 알고리즘이 enum 두 값 외이면 `out_feats` 미정의로 `UnboundLocalError` (`conv.py:169-225`). `else: raise ValueError` 필요.
- `to_dense()`가 `SparseTensor.batch_size`를 무시하고 `coords[:,0].max()+1`로 배치 크기를 재계산 (`utils/to_dense.py:275-278`) → `batch_size=4`인데 배치 3이 비어 있으면 dense 결과가 (3,...)이 됨. `dense()` 결과 shape이 메타데이터와 불일치.
- 빈 텐서일 때 `batch_size=0`인데 `to_dense`는 1로 가정 — 경로 간 불일치.
- max pooling backward에서 `in_val == out_val`인 **모든** 입력에 grad 복제 (`spatial.py:216-217`) — PyTorch는 1곳에만 라우팅. 동률 시 grad 합이 커지는 编향, 문서화 또는 수정 필요.

---

## 3. 성능 개선 기회

### 3.1 캐시 히트 시에도 `build_out_coords` 전체 재실행

`conv.py:151-177` — `neighbor_indices` 캐시를 확인하기 **전에** `build_out_coords`(가장 비싼 좌표 확장+중복 제거 단계)를 무조건 실행하고, 캐시 히트면 그 결과를 버립니다. 캐시 키 확인을 `build_out_coords` 앞으로 옮기면 반복 forward(학습 루프)에서 큰 이득.

### 3.2 transposed(s>1) 해시 테이블 매 호출 재구축

`conv.py:138-142` — 캐시(`tensor._cache.hashtable`)를 우회하고 매번 새로 만듭니다. 스케일된 좌표용 캐시 슬롯을 추가하면 됩니다.

### 3.3 프로브 시작 해시가 약함

`hash_coords_kernel` (`hash.py:132`): `(b<<24)^(x<<16)^(y<<8)^z` — 좌표가 255를 넘으면 필드가 겹쳐 충돌이 급증하고 프로브 길이가 길어집니다(LiDAR급 1000+ 그리드에서 특히). Python 쪽 `hash_coords()`는 소수 곱 해시인데 커널과 **서로 다른 함수**라는 것도 혼란 요인. 커널도 소수 곱 또는 murmur 스타일 믹싱으로 교체 권장.

### 3.4 GPU 텐서 `new_spatial_shape` → `torch.Size` 변환 시 원소별 동기화

`build_out_coords`가 spatial shape을 **GPU 텐서**로 반환하고(`kmap.py:254-258`), `SparseTensor.__init__`의 `torch.Size(spatial_shape)`가 원소별 `.item()` 동기화를 유발합니다. submanifold 경로는 `torch.Size`를 반환해 **반환 타입도 비일관**. 처음부터 Python tuple로 계산하면 됩니다 (값은 host에서 이미 알 수 있는 정수 연산).

### 3.5 기타

- `backward()`에서 `ctx.needs_input_grad` 확인 없이 feature/weight grad를 항상 둘 다 계산 — 마지막 레이어나 frozen weight 시 낭비.
- `build_hash_table_kernel`에 autotune이 걸려 있어 후보 config마다 삽입을 반복 실행 (멱등이라 정확성은 무관하나 워밍업 낭비).
- `compute_neighbor_indices` (`conv.py:12-75`)는 `(N_out, K, 4)` 텐서를 PyTorch로 만들고 `valid_flat.any()`로 host 동기화 — 향후 단일 Triton 커널(query에 오프셋 통합)로 대체 가능.
- 출력 좌표 미정렬(§2.4)로 gather 지역성 손실 — 정렬은 정확성과 성능을 동시에 개선.
- spconv가 쓰는 고급 전략(커널 위치별 gather/scatter 분리, 빈 kernel offset 스킵, kmap 정렬)은 장기 과제.

---

## 4. API / 설계 정리 필요 사항

| 위치 | 문제 | 권장 |
|---|---|---|
| `tensor.py:216-294` | `to()/cpu()/half()/float()`가 **self를 변형**하고 self 반환 — `torch.Tensor.to()`는 새 객체 반환이라 사용자 기대와 충돌 | 새 SparseTensor 반환으로 변경 (또는 명확히 문서화) |
| `tensor.py:455` | `randn()`이 `requires_grad=True` 기본 — `torch.randn` 기본과 다름, 사용자가 모르게 grad 추적 | `requires_grad` 인자 노출, 기본 False |
| `modules/conv.py:322-333` | `SparseConvTransposed3D.__init__`이 `subm`, `transposed=False` 인자를 받고 **무시** | 인자 제거 |
| `modules/conv.py:58-69` | `SparseConv3DBase` 기본값 `subm=True` — 베이스 클래스 기본값으로 부자연 | 명시 인자 강제 |
| `modules/conv.py:257-293` | `SubMConv3D`가 stride 인자를 받지만 검증 없음 (독스트링은 "Must be 1") | stride≠1이면 raise 또는 의미 정의 |
| `nn/modules/blocks.py:40-46` | `SparseConvBlock`이 이름과 달리 `SubMConv3D(stride=...)` 사용 — stride 다운샘플 블록이면 `SparseConv3D`가 정석 | 의도 확인 후 교체 |
| `kmap.py:6` | `from typing import *` | 명시 import |
| `kmap.py:183-206` | `filter_stride_offsets`가 주석과 달리 **no-op** | 구현하거나 제거 |
| `kmap.py:499-556` | 라이브러리 모듈 안에 `test_build_out_coords()`+`tqdm` import+`__main__` 블록, `build_out_in_map`은 `NotImplementedError` 스텁 | tests/로 이동, 스텁 제거 |
| `utils/spatial/updown.py` | 빈 파일 | 제거 또는 구현 |
| `funcs/__init__.py` | 존재하지 않는 파일을 참조하는 주석 처리된 한국어 코드 | 정리 |
| `config.py` | 전역 mutable dict — 스레드 안전 X, 테스트 격리 X, 컨텍스트 매니저 없음 | `with sparsetriton.config(algo=...)` 패턴 권장 |
| `hash.py:534` | assert 메시지("at least twice")와 실제 검사(`>= 1x`)가 불일치 | 일치시키기 |
| CPU 경로 전반 | Triton 커널이 CPU 텐서를 받으면 `ValueError: Pointer argument cannot be accessed` 같은 난해한 에러 (실행 확인: `SparseTensor.dense()` CPU에서 크래시) — 그런데 독스트링 예제 다수가 `device="cpu"`로 동작하는 것처럼 기술 | 진입점에서 `feats.is_cuda` 검사 + 명확한 에러, 독스트링 수정 |

---

## 5. 기능 공백 (널리 쓰이는 라이브러리가 되기 위한 요건)

우선순위 순:

1. **비정방(non-cubic) 커널 / per-axis stride·padding·dilation** — 현재 `assert k[0]==k[1]==k[2]` (`conv.py:101-127`). LiDAR 모델(SECOND, CenterPoint)은 `(3,1,1)` 류 커널과 `(2,2,1)` stride를 흔히 씁니다. 자체 `SparseResNet21D` 독스트링조차 stage 5에 `(1,3,1)` 커널을 명시하지만 현재 코드로는 불가능(실코드는 3으로 우회 — 문서·구현 불일치, `backbones/resnet.py:92` vs `:106`).
2. **Inverse/generative conv** — `SparseConvTransposed3D`는 좌표를 새로 생성하는데, U-Net 디코더에는 인코더의 좌표·kmap을 재사용하는 inverse conv(spconv의 `SparseInverseConv3d`)가 사실상 필수입니다.
3. **SparseTensor 연산 보강** — `cat`(채널 결합), `__mul__`, `detach()`, `requires_grad` 프로퍼티, `device`/`dtype` 프로퍼티, `from_dense()`, 인덱싱/배치 분리. 현재는 `replace`와 불완전한 `__add__`뿐.
4. **상호운용성** — spconv/torchsparse/MinkowskiEngine 텐서 ↔ SparseTriton 변환 유틸. 기존 코드베이스에서 갈아탈 통로가 채택률을 결정합니다 (테스트의 `[0,3,2,1]` 인덱스 셔플 같은 좌표 순서 차이를 라이브러리가 흡수해야 함).
5. **Global pooling** (per-batch global max/avg) — 분류 헤드에 필요, 현재 부재.
6. **AMP/autocast 정책** — `torch.autocast` 하에서 커널 dtype 처리 명세 및 테스트.
7. **결정론 모드** — `torch.use_deterministic_algorithms(True)` 대응 (atomic 누적·좌표 순서 문서화 포함).
8. `todo.md`에 이미 인지된 항목들(attention, 추가 백본)은 위 기반이 갖춰진 뒤가 적절합니다.

---

## 6. 테스트 / 품질 인프라

### 테스트 공백
- **풀링 값 검증 부재** — §1.1이 그 증거. dense `max_pool3d`/`avg_pool3d` 비교 + backward 검증 추가 필요.
- **BatchNorm 수치 검증 부재** — shape만 확인. `BatchNorm1d` 대비 또는 자체 수식 검증 필요 (fp16 케이스 포함 — §1.3을 잡았을 것).
- **upsample backward, pooling backward** 테스트 없음.
- **대규모 nnz 테스트 없음** — 해시 충돌·프로브 한도(§2.1, §2.2)는 nnz 10⁵~10⁶에서만 드러남. 주기 실행용 `@pytest.mark.slow` 스위트 권장.
- **doctest 미실행** — `pyproject.toml`에 doctest 옵션은 있지만 `--doctest-modules`가 없고, 실행하면 CPU 예제 다수가 실패할 것(§4 CPU 가드). 독스트링 예제를 실행 가능하게 고치고 CI에서 doctest 실행 권장.
- `test_config.py`가 전역 config를 변경 — 테스트 순서 의존성 위험. fixture로 원복 필요.
- 멀티배치 conv 정확성, 빈 텐서 통과, ResBlock end-to-end 학습 스모크 테스트 부재.

### 배포/프로젝트 인프라
- **LICENSE 파일 없음** — README와 classifier는 MIT를 선언하지만 파일이 없으면 법적으로 라이선스가 부여되지 않아 기업 사용자는 채택 불가. **가장 저렴하고 효과 큰 수정.**
- **CI 없음** (`.github/` 부재) — 최소한 lint(ruff)+mypy+CPU-safe 테스트, 가능하면 GPU runner. dev 의존성에 ruff/mypy가 있지만 강제 장치가 없음.
- `py.typed` 마커 없음 — 타입 힌트가 사용자에게 전달 안 됨.
- `benchmark_spconv_vs_sparsetriton.py:5` — `sys.path.insert(0, "/home/ptj0225/.openclaw/workspace/SparseTriton")` 하드코딩된 옛 경로.
- CHANGELOG, CONTRIBUTING 부재. PyPI 배포 플로우 부재.
- 문서 불일치: README의 spatial_shape `(D,H,W)` vs 코드 전반의 `(X,Y,Z)` 혼용, `sparse_conv3d` 독스트링의 `submanifold ... Defaults to False`(실제 True), ResNet21D 독스트링 vs 구현(§5.1), 한국어/영어 주석 혼재(공개 라이브러리라면 코드 주석은 영어로 통일 권장 — `implicit_hashfly_gemm.py:333-343`, `tile.py:50` 등).

---

## 7. 권장 로드맵

**Phase 1 — 신뢰성 (즉시)**
1. 풀링 좌표 버그 수정 + dense 비교 테스트 (§1.1)
2. BatchNorm 3종 크래시 수정 (§1.2–1.4)
3. `__add__` 좌표 검증 (§1.5)
4. Python 3.10 문법 정리 또는 최소 버전 상향 (§1.6)
5. LICENSE 파일 추가, CPU 진입 가드 + 명확한 에러
6. 알고리즘 분기 else-raise, 데드 config 노브 연결/제거

**Phase 2 — 대규모 정확성·성능**
1. 해시 키를 64-bit 패킹 좌표로 교체 (§2.1)
2. 프로브 실패 감지 (§2.2)
3. 출력 좌표 정렬 → 결정론 + 지역성 (§2.4)
4. 캐시 히트 시 build_out_coords 스킵, transposed 해시 캐시 (§3.1–3.2)
5. fp32 grad 누적 (§2.6), bwd_weight 경계 검사 통일 (§2.5)
6. 대규모 nnz 회귀 테스트 + CI

**Phase 3 — 채택 확대**
1. 비정방 커널/stride (§5.1), inverse conv (§5.2)
2. SparseTensor 연산 보강 + 상호운용 유틸 (§5.3–5.4)
3. BatchNorm 표준 호환 모드 (§2.7)
4. 문서 사이트, 벤치마크 공개(spconv/torchsparse 대비), PyPI 배포

---

## 부록: 검증에 사용한 재현 스니펫

```python
# §1.1 풀링 버그
import torch
from sparsetriton import SparseTensor
from sparsetriton.nn.functional import sparse_pooling
coords = torch.tensor([[0,x,y,z] for x in range(2) for y in range(2) for z in range(2)],
                      dtype=torch.int16, device="cuda")
feats = torch.arange(8, dtype=torch.float32, device="cuda").reshape(8,1) + 1
sp = SparseTensor(feats, coords, spatial_shape=(4,4,4), batch_size=1)
out = sparse_pooling(sp, kernel_size=2, padding=0, stride=2, mode="max")
# 기대: coords [[0,0,0,0]], feats [[8.]] — 실제: 음수 좌표 4개

# §1.2–1.4 BatchNorm
from sparsetriton.nn.modules import SparseBatchNorm
SparseBatchNorm(4).reset_parameters()                          # AttributeError
# fp16: sparse_batch_norm(randn(...).half(), training=True)    # RuntimeError
# SparseBatchNorm(4, track_running_stats=False).eval()(sp)     # TypeError
```
