# MoE Offload on GH200 - llama.cpp 実装計画 / 作業ログ

## 引数
- skill 引数: `--interactive llama.cpp ../llamacppは見ないで作業して`
- target: `llama.cpp`（公式 repo を shallow clone）
- `--interactive`: ON。GH200 上のコマンドはユーザーが実行し、結果を貼り付ける
- 追加指示: `../llamacpp`（隣のディレクトリ）は参照しない。参照していない

## Phase 0 - target
- clone: `https://github.com/ggml-org/llama.cpp`（depth 1）、場所は `llamacpp2/llama.cpp`
- base commit: `d293b7dad189d01344efb3784be2c6021788af67`（2026-12-04, "llama : return an error instead of aborting when a batch exceeds n_batch or n_ubatch (#30523)"）
- 作業ブランチ: `moe-offload-gh200`（未コミット）
- repo のルール（AGENTS.md）: commit/push の前に確認を取る。commit trailer は `Assisted-by:`。コードは ASCII のみ、コメントは短く
- GH200 への同期方法: 共有ファイルシステム（`/home/c64088` を両方のマシンが同じパスで見る。step1 の結果ファイルがそのまま見えたことで確認）
  - 注意: home が x86 マシンと共有されている。`~/.local/bin/cmake` は x86 用の pip wheel なので GH200 では動かない（Exec format error）。build ディレクトリはアーキテクチャごとに分ける（`build-gh200`）

## Phase 1 - 環境チェック [GH200]
- スクリプト: `moe_offload/gh200/step1_env_check.sh` -> `moe_offload/gh200/results/step1.txt`
  - skill 同梱の `gh200_env_check.sh` に加え、`probe_placement.cu` を build して実行する。probe の内容:
    デバイス属性（ATS, hostNumaId, GPU メモリの NUMA id）、EGM の粒度と DEVICE/HOST_NUMA 混在マッピング、
    mmap+mbind による HBM ノード/CPU ノードへの配置と GPU からの読み出し、move_pages での配置確認、
    mbind 済みメモリへの cudaMemcpy(H2D)、配置ごとの GPU 読み出し帯域
- 結果（round trip 1, 2026-12-04, host gh1）:
  - Rocky 9.9, kernel 5.14.0-741 aarch64+64k、**ページサイズ 65536**、THP=always
  - GH200 480GB x1, HBM 97871 MiB, driver 620.70.10, CUDA 13.5（nvcc 13.5.37）, Addressing Mode ATS
  - `pageableMemoryAccess=1 usesHostPageTables=1` -> ATS あり
  - **hostNumaId=-1** -> EGM モードではない。HOST_NUMA で cuMemCreate できるかは probe で確認する
  - NUMA: node0 = CPU 72 コア + 約 478 GiB LPDDR5X、**node1 = HBM 95 GiB（CPU なし）**、node2-8 = 0 MB（MIG 用の予約ノード）。nvidia-smi topo の "GPU NUMA ID" は 1
  - `CoherentGPUMemoryMode: "numa"`, `EnableNUMA: 1`, `numa_balancing=0`
  - numaif.h / libnuma あり、`ulimit -l` unlimited, gcc 11.5
  - cmake: `~/.local/bin/cmake` が x86 のバイナリで動かない -> build スクリプトで aarch64 用の cmake を探す（なければ venv を作って pip で入れる）
  - probe: `errno` の include 漏れでコンパイルに失敗した -> 修正して round trip 2 で再実行する
  - 判断: **numa バックエンドが使える見込みが高い**（HBM が CPU なしの NUMA ノード 1、ATS あり）。EGM は hostNumaId=-1 なので使えない可能性が高い。auto で egm が選ばれるのは、HOST_NUMA の cuMemCreate が成功し、かつ slab が粒度の倍数の場合だけ

## Phase 2 - recon（base commit 時点）

### 1. MoE expert テンソル
- 名前: `blk.N.ffn_{gate,up,down,gate_up}_exps.weight`（`src/llama-arch.cpp:571-574`）。op は `GGML_OP_MUL_MAT_ID`（`src/llama-arch.cpp:1223-1226`）
- ggml の形状は `ne = [n_in, n_out, n_expert]`。`ne[2]`（expert）が最も遅い次元なので、expert ごとに連続した slab になる。slab のバイト数は `nb[2]`
- 付随テンソル: `ffn_*_exps.scale`（scalar / per-expert / per-expert x 出力チャネル, `src/llama-model-loader.cpp:1334-1359`）、`ffn_*_exps.bias` など。いずれも小さいので **GPU に残す**（v1）
- 共有 expert（`ffn_*_shexp`）は通常の密テンソルなので対象外
- `common/common.h:1296` の `LLM_FFN_EXPS_REGEX = "\.ffn_(up|down|gate|gate_up)_(ch|)exps"` には `chexps` も含まれるが、本機能は `_exps.weight` だけを対象にする

### 2. layer / expert 番号
- llama.cpp の layer 番号は `blk.N` の N で、transformer block の絶対 index（dense な先頭層も数える。例: DeepSeek の `n_layer_dense_lead`）
- expert 番号は `ne[2]` 方向の index。convert_hf_to_gguf は HF の expert をその順に stack するので、HF の expert id と同じ
- llama.cpp には expert parallel がない。expert id は常にグローバル
- MTP/NextN 層（`blk.N` で N >= n_layer）も exps を持つことがある
- **count ファイルの番号規約はユーザーに確認中**（提案: layer = `blk.N` の N、expert = HF の expert id）

### 3. 確保と読み込みの経路
- tensor ごとの buft 選択: `llama_model_loader::create_tensor` 内の `buft_for_tensor`（`src/llama-model-loader.cpp:1369-1440`）。`-ot` のオーバーライドもここで処理される
- ggml context は (buft, lazy) ごとに 1 つ（`ctx_for_buft`, `src/llama-model-loader.cpp:1218-1248`）
- **実際の確保**: `llama_model::load_tensors` のバッファ作成ループ（`src/llama-model.cpp:2018-2112`）にある `ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)`（`:2075`）
  - `ggml_backend_buft_alloc_buffer_n_default` は `data != NULL` のテンソルを飛ばす（`ggml/src/ggml-backend.cpp:71`）。context 内のテンソルが全部確保済みなら NULL を返す（`:149`）
  - フック: このループの直前で、CUDA buft の ctx にある exps テンソルを配置済みバッファに `ggml_backend_tensor_alloc` しておく。残りは従来どおり確保される
- 読み込み: `llama_model_loader::load_all_data`（`src/llama-model-loader.cpp:1733-`）
  - mmap: `ggml_backend_tensor_set` -> buffer iface の `set_tensor`
  - mmap なし: `bufs[0]` の buft がデバイスの既定 buft と同じなら、pinned staging バッファから `ggml_backend_tensor_set_async` -> CUDA backend の `set_tensor_async`（`ggml/src/ggml-cuda/ggml-cuda.cu:2978`）

### 4. カーネル
- CUDA の `mul_mat_id`（MMQ / MMVQ / cuBLAS 経路）は `tensor->data` と `nb[]` だけを使い、キャッシングアロケータには依存しない
- CUDA backend が「自分のバッファ」と判定する方法は 2 つ:
  - buft: `iface.get_name == ggml_backend_cuda_buffer_type_get_name`（`ggml-cuda.cu:1280`）
  - buffer: `iface.free_buffer == ggml_backend_cuda_buffer_free_buffer`（`:1045`）。`buffer->context` は `ggml_backend_cuda_buffer_context*` に cast される（cpy_tensor など）
  - 方針: 配置済みバッファは **CUDA の buft と iface をそのまま使い**、context に「解放方法」と「host から書き込めるか」の 2 項目だけを足す。scheduler・supports_op・cpy はすべて従来どおり動く
- quantized テンソルの alloc size は行のパディング分 nbytes より大きいことがある（`ggml-cuda.cu:1306-1316`, MATRIX_ROW_PADDING）。パディングはテンソル末尾に付く（最後の run に入れる）

### 5. 確保後に重みを動かすもの
- CUDA にはテンソルの repack（extra buft）がない。CPU の repack は CPU buft にだけ適用される
- `--fit`（既定 on, `common/common.h:505`）: no_alloc で試しに load し、ngl や `-ot` を自動で決める。exps テンソルはすべて VRAM に載る前提で見積もるので、offload と組み合わせると誤った判断になる -> counts 指定時は fit を無効にする
- split mode `row` / `tensor` では exps が CUDA 以外の buft（split / meta）に入る -> v1 では対象外とし、警告を出してスキップする
- CUDA graph: 重みのポインタは固定なので問題ない

### 6. 既存の offload 機能（壊さないこと）
- `-ot/--override-tensor`, `-cmoe/--cpu-moe`, `-ncmoe/--n-cpu-moe`: exps を CPU buft に置き、**CPU が計算する**。CPU buft のテンソルは本機能の対象外
- `--moe-cache-mib`, `--moe-cache-cpu-share`（実験的, `src/llama-moe-cache.*`）: host に置いた expert を GPU 上のキャッシュへ実行時にコピーする。本機能のテンソルは CUDA buft なので moe-cache からは見えず、両者は干渉しない

## Phase 3 - 設計（2026-12-04 ユーザーが承認）

- 決定事項: 対象モデルは **gpt-oss-120b MXFP4**、count ファイルの layer は **`blk.N` の N**、既定の丸めは gpu-up、count にない MoE 層はエラー、counts 指定時は fit を off
- gpt-oss-120b の slab: gate/up/down とも `[2880, 2880, 128]` MXFP4 で、1 expert あたり 2880/32*17*2880 = **4,406,400 B**（64 KiB でも 2 MiB でも割り切れない）。1 層の 1 expert は 3 テンソル分で 13,219,200 B。auto は 3 テンソルとも numa を選ぶ見込み。境界ごとのずれは最大 64 KiB（slab の 1.5%）

### CLI（`common/arg.cpp`, env 名は `LLAMA_ARG_*`）
| option | 型 / 既定 | 内容 |
|---|---|---|
| `--moe-offload-counts PATH` | path / なし | `{layer_id: {expert_id: count}}` の JSON。指定すると有効になる。layer_id は `blk.N` の N、expert_id は HF の expert index（確認待ち） |
| `--moe-offload-gpu-experts N` | int | HBM に残す (layer, expert) の総数 |
| `--moe-offload-gpu-experts-per-layer K` | int | 1 層あたりの数。policy は per-layer になる |
| `--moe-offload-gpu-budget-gib X` | float | expert 用の HBM 予算。実際の per-expert サイズで N に換算する |
| `--moe-offload-policy global\|per-layer` | global | |
| `--moe-offload-backend auto\|egm\|numa\|uvm` | auto | |
| `--moe-offload-numa-rounding gpu-up\|gpu-down` | gpu-up | ページ（egm で丸める場合は 2 MiB）境界をまたぐ部分をどちらに割り当てるか |

- 予算 3 種のうち、ちょうど 1 つが必須（排他）
- counts を指定すると `fit_params=false` にしてその旨をログに出す（理由は Phase 2-5）
- 伝搬: `common_params` -> `common_model_params_to_llama` -> `llama_model_params` の新フィールド -> `llama_model::load_tensors`
  - JSON は `common/` で読む（vendor の nlohmann）。`(layer, expert, count)` の配列にして C API に渡す。`src/` は JSON に依存しない
  - JSON の構文/型の検証は common で行う: 負の count、非数値、整数でない id は即エラー
- 新しい C API（`include/llama.h`）:
  ```c
  struct llama_moe_offload_count { int32_t layer; int32_t expert; double count; };
  enum llama_moe_offload_policy   { LLAMA_MOE_OFFLOAD_POLICY_GLOBAL, LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER };
  enum llama_moe_offload_backend  { LLAMA_MOE_OFFLOAD_BACKEND_AUTO, _EGM, _NUMA, _UVM };
  enum llama_moe_offload_rounding { LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP, _GPU_DOWN };
  // llama_model_params に追加:
  const struct llama_moe_offload_count * moe_offload_counts; size_t n_moe_offload_counts; // NULL = 無効
  int32_t moe_offload_gpu_experts; int32_t moe_offload_gpu_experts_per_layer; double moe_offload_gpu_budget_gib; // 未指定は -1
  enum ... moe_offload_policy, moe_offload_backend, moe_offload_rounding;
  ```

### 配置の選択（`src/llama-moe-offload.{h,cpp}`、`plan_placement.py` の移植）
- ロード時、ctx_map（テンソルのメタ情報）ができた後、バッファを確保する前に 1 回だけ計算する
- E = exps テンソルの `ne[2]`（= `hparams.n_expert`）。モデルの MoE 層の集合 = exps テンソルを持つ `blk.N`
- 検証（すべてエラーで停止する）:
  - ファイルに、モデルの MoE 層ではない layer がある
  - expert >= E、count < 0
  - モデルの MoE 層のうち、ファイルにない層がある（MTP 層を load する場合も含める必要がある）
- アルゴリズムは oracle と同じ: global は全 (layer, expert) を (-count, layer, expert) で並べて上位 N、per-layer は各層で上位 k = N // L。ファイルにない expert の count は 0
- byte 予算: 1 expert あたりのバイト数 B = 「1 層の全 exps テンソルの slab の合計」の、全 MoE 層での平均（整数に切り捨て）。量子化の混在（Q4_K_M など）で層ごとにサイズが違うため平均を使う。`N = floor(X * 2^30 / B)`。B はログに出す（oracle に `--expert-bytes B` で渡せば同じ N になる）
- GPU に載っていない層（`-ngl` で一部だけ GPU、`-ot` で CPU）: 選択には数えるが配置は適用しない（ログに出す）

### バックエンドの決め方（テンソル単位、`auto`）
```
slab = nb[2]
egm_gran = max(DEVICE, HOST_NUMA の最小粒度)   # 実行時に問い合わせる
if egm が使える and slab % egm_gran == 0      -> egm（expert 単位で正確に配置）
elif numa が使える（ATS かつ GPU メモリの NUMA ノードあり） -> numa（ページ単位。境界は rounding 規則で丸める）
elif egm が使える                             -> egm。run 境界を 2 MiB に丸める（= グループ化。実際の配置をログに出す）
else                                          -> エラー
```
- `egm` / `numa` / `uvm` を明示した場合はそのバックエンドを強制する。egm で slab がずれる場合は、丸めた結果をログに出す
- run 境界の丸めは 1 つの純粋関数で行う: `(runs, gran, rounding) -> 整列済み区間`。numa（gran = ページ）と egm のグループ化（gran = 2 MiB）で共用する。mbind / cuMemMap の前に整列・連続・重なりなしを assert する
- GGUF の量子化 slab が 2 MiB の倍数になることはまれ（例: Qwen3-30B-A3B の Q4_K gate は 884736 B）。実際にはほとんどのテンソルが numa になる見込み

### mapping レイアウト
- 方式 1（同じ配置が続く expert の run ごとに map する）を採る。expert の並べ替えはしない。router は変更しない

### ggml-cuda 側（薄いアロケータ）
- `ggml-cuda.cu` に追加し、`get_proc_address` で公開する（GGML_BACKEND_DL 構成でも動く）:
  - `ggml_backend_cuda_moe_offload_info(buft, &info)`: CUDA buft かどうか、egm 粒度、ページサイズ、host NUMA id、GPU NUMA id、ATS、egm/numa/uvm が使えるか
  - `ggml_backend_cuda_moe_offload_alloc_buffer(buft, backend, size, n_runs, offs[], is_gpu[])`: 整列済みの run を受け取り、配置済みバッファ（CUDA buft と CUDA iface をそのまま使う）を返す
- バックエンドごとの実装:
  - egm: `cuMemAddressReserve` + run ごとに `cuMemCreate`(DEVICE / HOST_NUMA) + `cuMemMap` + `cuMemSetAccess`(device)。解放は unmap -> address free
  - numa: `mmap` + run ごとに `mbind(MPOL_BIND, MPOL_MF_STRICT)`（libnuma を使わず syscall を直接呼ぶ）。書き込みは CPU の memcpy（first touch でポリシーどおりのノードに確保される）。GPU は ATS で読む
  - uvm: `cudaMallocManaged` + `cudaMemAdvise(PreferredLocation, AccessedBy)` + prefetch
- `ggml_backend_cuda_buffer_context` に `host_access` と `release` を追加する。host_access なら set/get/memset/clear と、backend の set/get_tensor_async は CPU の memcpy で処理する
- HIP/MUSA と Linux 以外ではこの機能をビルドしない（info が「使えない」を返す）

### マルチ GPU
- layer split では、テンソルが置かれた CUDA デバイスごとに、そのデバイスの hostNumaId / GPU NUMA id を使う
- row / tensor split は v1 では対象外（警告を出してスキップ）

### ログ（起動時に 1 回）
- テンソルごと: backend、理由（slab と egm 粒度の比較）、numa ならページサイズ・rounding・丸めた境界の数・GPU バイトのずれ
- 層ごと: GPU/CPU の expert 数と GiB、hit rate、GPU expert のリスト（oracle と比較するため）
- 全体: 重み付き GPU hit rate、GPU/CPU の GiB

### non-goals（v1）
- 実行時の再配置、HBM への prefetch、オンラインでのプロファイリング、row/tensor split、付随テンソル（scale/bias）の offload

### テスト
- `tests/test-moe-offload.cpp`（CPU のみ）: 選択関数（合成 counts、oracle の出力を埋め込んで比較）、整列関数（4 KiB / 64 KiB ページ、gpu-up / gpu-down、1 ページより短い run、2 MiB グループ化）
- `moe_offload/oracle_compare.sh`: ランダムな counts を作り、`plan_placement.py` と C++ 実装の結果を比較する

## Round trip 記録
| # | 内容 | 状態 |
|---|---|---|
| 1 | env check + placement probe | 完了（probe はコンパイルエラー。修正済み） |
| 2a | build + テスト + probe + e2e | build 失敗（コードではなく環境の問題）。probe は成功 |
| 2b | 同上（スクリプト修正後に再実行） | build 失敗: `placed.cu(174)` でマクロ名と enum 名が衝突（`#define GGML_CUDA_PLACED_EGM` が `case GGML_CUDA_PLACED_EGM:` を空にした）。マクロ名を `GGML_CUDA_PLACED_HAVE_EGM` に変えて修正。probe の sum は修正後すべて OK、帯域は 2a と同じ（numa の CPU 側 351 GB/s、EGM の host 側 90 GB/s） |
| 2c | 再実行 | **全項目 PASS**（詳細は下） |
| 4a | bench（合成 counts） | 全構成が引数エラーで即終了: `llama-batched-bench` は `--no-warmup` を受け付けない。フラグを削除し、x86 build で 3 パターンの引数が parse を通ることを確認した |
| 4b | bench 再実行 | 完了（下表）。スクリプトの表の抽出に B=1 の行しか残らないバグがあったので修正した（生データは results/bench_*.out） |

## Phase 4 - 実装（2026-12-04）

### 変更ファイル
| file | 内容 |
|---|---|
| `include/llama.h` | `llama_moe_offload_count`、policy / backend / rounding の enum、`llama_model_params` の新フィールド |
| `src/llama-moe-offload.{h,cpp}`（新規） | count の検証、N への換算、選択（plan_placement.py の移植）、run の作成、整列関数、backend の選択、`llama_moe_offload_apply`（テンソルの配置とログ）、`LLAMA_MOE_OFFLOAD_DUMP` での JSON 出力 |
| `src/llama-model.cpp` | `load_tensors` のフック（バッファ確保の前に配置する）、context 内の全テンソルが配置済みなら通常の確保を飛ばす、既定値 |
| `src/CMakeLists.txt` | 新しい source を追加 |
| `ggml/include/ggml-cuda.h` | `ggml_cuda_placed_info` と、proc address で取得する 2 関数の typedef |
| `ggml/src/ggml-cuda/placed.{cuh,cu}`（新規） | 環境の問い合わせ（ATS, GPU/CPU の NUMA ノード, EGM の試し確保）と、egm / numa / uvm の確保・解放 |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | buffer context に `host_access` と `release` を追加。host_access なら set/get/memset/clear/2d/_n と backend の async 版を CPU の memcpy で処理し、cpy_tensor は false を返す（get/set 経由に回す）。`get_proc_address` に 2 関数を登録 |
| `common/common.{h,cpp}` | params のフィールド、count JSON の読み込み、`llama_model_params` への受け渡し |
| `common/arg.cpp` | 7 つのオプション（env `LLAMA_ARG_MOE_OFFLOAD_*`）と、parse 後の検証（予算はちょうど 1 つ、fit を off） |
| `common/speculative.cpp` | 別モデルの draft では counts を消す |
| `tests/test-moe-offload.cpp` + `tests/CMakeLists.txt` | CPU 単体テスト、oracle 比較用の出力モード |

### numa バックエンドの細部
- CPU ノード: `cudaDevAttrHostNumaId`（EGM のときだけ有効）。-1 なら GPU の PCI デバイスの sysfs `numa_node` を使う。GPU ノード: `cudaDevAttrNumaConfig/NumaId`。env の `GGML_CUDA_PLACED_{GPU,CPU}_NODE` で上書きできる
- `mmap(MAP_NORESERVE)` の後、run ごとに `mbind(MPOL_BIND, MPOL_MF_STRICT)`（syscall を直接呼ぶ。libnuma には依存しない）。境界は呼び出し前に `llama_moe_offload_align_runs` で整列済みで、alloc 側でも assert する
- 重みの書き込みは CPU の memcpy。first touch でポリシーどおりのノードに確保される

### ローカル（x86, CPU のみ）での確認結果
- CPU build（llama, common, cli, server, test）: warning なし
- `test-moe-offload`: all passed（選択、tie-break、per-layer、予算換算、検証エラー 5 種、整列 = 4 KiB / 64 KiB / 2 MiB x gpu-up / gpu-down x slab 5 種 x 乱択 50 回、1 ページより短い run の消滅、backend の選択）
- `oracle_compare.py`: **300/300 が plan_placement.py と一致**（global / per-layer、N / K / GiB、同点、まばら、整数と小数の count）
- CLI の検証: ファイルがない、id が整数でない、予算がない、予算が 2 つ、counts なしで予算だけ、backend 名の誤り、いずれもエラーで停止することを確認
- CUDA のコード（placed.cu, ggml-cuda.cu の変更）は手元に nvcc がないので **未コンパイル**。`test_placed_buffer.cpp` は stub ヘッダで構文だけ確認した

### 合成 count ファイル
- `moe_offload/counts_SYNTHETIC_gpt-oss-120b.json`: **合成データ（機能テスト専用）**。36 層 x 128 experts、層ごとにランダムな順序の Zipf(0.9)
- 20 GiB の予算での oracle の結果: 1624 experts を GPU に（1 層 45-46 個）、重み付き hit rate 0.766

### GH200 用スクリプト（`moe_offload/gh200/`）
- `env.sh`: aarch64 で動く cmake を探す（なければ `.venv-aarch64` に pip で入れる）
- `step2_build_test.sh`: CUDA build（sm_90）、test-moe-offload、oracle 比較、`test_placed_buffer`（MXFP4 [2880,2880,8] の mul_mat_id を n_tokens 1/8/64/512 で通常バッファと bit 単位で比較、move_pages / VMM のプロパティ、HBM と host の帯域、alloc/free のリーク）、`test-backend-ops -o MUL_MAT_ID`、probe、uvm パラメータ。MODEL が設定されていれば e2e も実行する
- `e2e_check.sh`: base / off20（global 20 GiB）/ pl32（per-layer 32, gpu-down）の 3 構成。各構成で greedy 生成と perplexity（16 chunks）を比較、placement dump と oracle の比較、`numa_maps` のページ位置（ロード直後と最後）、デバイスメモリのピーク
- `bench.sh`: llama-batched-bench（pp512 / tg128, npl 1,8,32）で base、offload 40/20/10 GiB、`--n-cpu-moe 36/18` を測る

## Round trip 2a の結果（2026-12-04 21:26）
- **実行環境が 2 つある**: 同じファイルが host からは `/home/c64088/...`、コンテナからは `/workspace/...` に見える
  - 2a はコンテナ側から実行された: CUDA 13.4, Python 3.12, `/usr/bin/cmake` なし
  - step1 は host 側: Rocky 9.9, CUDA 13.5
  - `build-gh200/` は 21:24 に host 側の `/home` パスから作られた cache（途中まで build 済み）で、コンテナ側では「source が違う」というエラーになった
  - 対策: build ディレクトリをチェックアウトのパスごとに分ける（`build-gh200-<md5 6 桁>`）。build に失敗したら e2e は実行しない。出力が空なら一致とはみなさない
- e2e はバイナリがないまま実行され、出力が空どうしで `GENERATION_IDENTICAL=PASS` と出た -> **誤判定**。上の対策で修正済み
- MODEL: `../../llamacpp/gptoss-120b/gpt-oss-120b-MXFP4.gguf`（63.4 GB、単一ファイル）。モデルファイルを入力として使うだけで、`../llamacpp` のコードは見ていない
- **probe の結果**（コンテナ, CUDA 13.4）:
  - `hostNumaId=0`, `numaConfig=1`, `numaId=1`。step1 で -1 と出たのは env check の `#ifdef CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID` が誤っていたため（enum なので #ifdef は常に偽）
  - **EGM は使える**: DEVICE と HOST_NUMA の粒度はどちらも 2 MiB。HOST_NUMA の chunk を map でき、location type=3 になっている
  - **numa も使える**: mbind で GPU 半分 / CPU 半分に分けた配置が move_pages で確認でき、GPU で読んだ後もページは移動していない。unaligned な addr は EINVAL。mbind 済みメモリへの cudaMemcpy(H2D) も正しく動く
  - GPU から読み出す速さ（単純な sum カーネル、1 GiB / 512 MiB）:
    | 配置 | GB/s |
    |---|---|
    | cudaMalloc (HBM) | 1609 |
    | egm DEVICE chunk | 1012 |
    | **egm HOST_NUMA chunk** | **90** |
    | numa GPU ノード (HBM, ATS) | 1017 |
    | **numa CPU ノード (LPDDR5X, C2C, ATS)** | **358** |
    | managed（advice なし） | 1585 |
  - "sum MISMATCH" は probe のバグ（uint32 の加算があふれていた）で、データの問題ではない。修正済み
  - **EGM の HOST_NUMA は ATS 経由の numa より約 4 倍遅い** -> auto で egm を優先する設計を見直すべきか、ユーザーに確認する
  - uvm パラメータ: `uvm_ats_mode=1`, `uvm_perf_access_counter_migration_enable=-1`（ドライバの既定）, `uvm_disable_sam_migration=N`
- **決定（ユーザー承認）: auto は numa を優先する**（numa が使えれば常に numa。使えないときだけ egm を使い、slab が割り切れなければ run を丸める）。skill の既定（割り切れれば egm）からの意図的な変更で、理由は上の実測。`--moe-offload-backend egm` を指定すれば egm を強制できる

## Round trip 2c の結果（2026-12-04 21:33-21:39、コンテナ, CUDA 13.4）

### build とテスト
- build（sm_90, Release）: **PASS**
- `test-moe-offload`（CPU 単体）: PASS。oracle 比較: **300/300 一致**
- `test-backend-ops -o MUL_MAT_ID -b CUDA0`（既存の MoE テスト）: OK
- `test_placed_buffer`: **PASS**
  - numa / egm / uvm それぞれ x gpu-up / gpu-down で、MXFP4 [2880,2880,8] の mul_mat_id（n_tokens 1/8/64/512）が通常の CUDA バッファと **bit 単位で一致**
  - numa: 各 expert の中央ページが期待どおりのノードにあり、GPU で読んだ後の移動は 0。egm: VMM の location type が期待どおり
  - 整列後の run（slab 4406400, 64 KiB）: gpu-up では GPU run が外側に広がり（例 [0, 4456448)）、gpu-down では内側に縮む（[0, 4390912)）
  - alloc/free を 5 回繰り返した後: RSS +0 KiB、デバイスメモリ +0 MiB
  - 速さ（expert 8 個 x 4.2 MiB, n_used 4）:
    | backend | n_tokens | HBM | host |
    |---|---|---|---|
    | numa | 1 | 774 GB/s | 284 GB/s |
    | numa | 32 | 502 GB/s | 192 GB/s |
    | egm | 1 | 821 GB/s | 79 GB/s |
    | egm | 32 | 503 GB/s | 72 GB/s |
    | uvm | 1 | 822 GB/s | 329 GB/s |
    | uvm | 32 | 507 GB/s | 477 GB/s（ほぼ HBM と同じ = ページが GPU に移動したとみられる。uvm は advisory なので想定どおり） |

### e2e（gpt-oss-120b MXFP4、counts は**合成データ**）
| 構成 | peak device memory（gen / ppl） | PPL（16 chunks） | ppl の 1 pass あたり | placement vs oracle | numa_maps | 生成 | PPL 一致 |
|---|---|---|---|---|---|---|---|
| base（全部 GPU） | 65638 / 61020 MiB | 5.1653 +/- 0.19396 | 0.18 s | - | - | - | - |
| off20（global, 20 GiB, gpu-up） | 28217 / 23599 MiB | 5.1653（16 chunks すべて同じ値） | 0.28 s | PASS（36 層一致） | PASS（ロード後 / 終了時: bind:1 20.19 GiB はすべて node1、bind:0 36.55 GiB はすべて node0） | 同一 | PASS |
| pl32（per-layer 32, gpu-down） | 21910 / 17291 MiB | 5.1653 | 0.31 s | PASS | PASS（スナップショットはロード途中のもので、resident は 9 GiB 程度） | 同一 | PASS |

- off20: デバイスメモリは 61020 -> 23599 MiB で **-36.5 GiB**（CPU 側の予定は 36.74 GiB、gpu-up で GPU に回った分 +0.19 GiB と一致）。oracle: 1624 experts、重み付き hit rate 0.766（合成データ）
- off20 の丸め: 108 テンソル合計で GPU が要求より +204,905,472 B（+0.19 GiB, 1 テンソル最大 +2.4 MB）。1 テンソルは 62 run
- pl32 の丸め（gpu-down）: 合計 -167,460,864 B（GPU 側が要求より少ない = 予算が上限として守られている）
- PPL は 1 chunk 512 tokens の prefill なので、GPU の hit rate が低いと遅くなる（0.18 -> 0.28 / 0.31 s）
- 注意: llama.cpp の INFO ログ（配置のサマリ）は既定の verbosity では出ない。`-lv 4` が必要。bench.sh には追加済み
- 未確認: pl32 の numa_maps は最後のスナップショットもロード途中のもので、警告ではなく測定の限界。off20 では計算後も移動がないことを確認できている

## Phase 5-5 - 性能（round trip 4b, 2026-12-04 21:44, gpt-oss-120b MXFP4, **合成 counts**）
llama-batched-bench: pp512 / tg128、B = 同時シーケンス数。S_PP / S_TG は t/s。peak は nvidia-smi のデバイスメモリ使用量（KV と compute buffer を含む）

| 構成 | peak HBM | GPU hit rate | S_PP B=1 | S_PP B=8 | S_PP B=32 | S_TG B=1 | S_TG B=8 | S_TG B=32 |
|---|---|---|---|---|---|---|---|---|
| base（全部 GPU） | 61.3 GiB | 1.000 | 3333 | 4374 | 4421 | 224.3 | 633.6 | 1162.2 |
| offload 40 GiB | 44.7 GiB | 0.919 | 3075 | 3907 | 3951 | 177.6 | 495.3 | 1055.1 |
| offload 20 GiB | 24.7 GiB | 0.766 | 2258 | 2702 | 2721 | 147.6 | 355.0 | 772.3 |
| offload 10 GiB | 14.6 GiB | 0.624 | 1877 | 2168 | 2181 | 136.4 | 305.1 | 623.0 |
| `--n-cpu-moe 18`（既存。半分の層の expert を CPU が計算） | 33.0 GiB | - | 2417 | 2888 | 2905 | 121.1 | 311.7 | 570.2 |
| `--n-cpu-moe 36`（既存。全層の expert を CPU が計算） | 4.6 GiB | - | 1871 | 2235 | 2209 | 77.7 | 183.7 | 391.9 |

考察:
- decode（S_TG）: offload 20 GiB は HBM 24.7 GiB で 148 t/s。`--n-cpu-moe 18`（HBM 33.0 GiB, 121 t/s）より **HBM が 8 GiB 少なく、22% 速い**。offload 10 GiB（14.6 GiB）でも 136 t/s で、`--n-cpu-moe 18` より速い。B=32 でも offload 20 GiB は 772 vs 570 t/s
- prefill（S_PP）: `--n-cpu-moe 18` が offload 20 GiB より約 7% 速い（2417 vs 2258、ただし HBM は 8 GiB 多い）。大きな batch では、既存の方式が CPU の expert を GPU にコピーして計算するので、C2C で直接読む本方式との差が小さい。offload 10 GiB と `--n-cpu-moe 36` の prefill はほぼ同じ
- hit rate と速さの関係: base 224 -> 0.92 で 178 -> 0.77 で 148 -> 0.62 で 136 t/s（B=1 の decode）
- **注意: hit rate は合成 counts（Zipf 0.9）での値。実際の routing 統計では hit rate と速さが変わる。** 本方式の利点は hit rate が高いほど大きくなる

## Phase 6 - まとめ
- 新しいオプション: `--moe-offload-counts`, `--moe-offload-gpu-experts | --moe-offload-gpu-experts-per-layer | --moe-offload-gpu-budget-gib`, `--moe-offload-policy`, `--moe-offload-backend`, `--moe-offload-numa-rounding`（env は `LLAMA_ARG_MOE_OFFLOAD_*`）。配置のダンプは env `LLAMA_MOE_OFFLOAD_DUMP=path`
- 起動例: `llama-server -m gpt-oss-120b-MXFP4.gguf -ngl 999 --moe-offload-counts counts.json --moe-offload-gpu-budget-gib 20 -lv 4`
- 未確認のこと:
  - 実際の routing 統計での性能
  - マルチ GPU（layer split）。GH200 x1 しかない
  - egm / uvm を強制した e2e（GPU テストでは bit 単位で一致を確認済み）
  - 長時間運用でのページ移動（off20 の perplexity 1 回分では移動 0）
  - pl32 の numa_maps の最後のスナップショットはロード途中のもの
  - `GGML_BACKEND_DL` 構成
  - HIP/MUSA の build（コードは除外してあるが未ビルド）
- 既知の制限:
  - fit を自動で off にする
  - row/tensor split は対象外
  - scale/bias は GPU に残す
  - no_alloc（メモリ見積もり）では配置しない
  - placed buffer はメモリの内訳で CUDA として全量が数えられる
  - mmap ロードでは CPU 側の expert をファイルの page cache とは別にコピーする（host RAM を約 2 倍使う）
- 次の候補:
  - 実データでの bench
  - mmap のページを CPU 側の expert として直接使う（コピーを省く）
  - prefill のとき、CPU 側の expert を GPU に一時コピーして計算する（既存の op offload と同じ考え方）
- skill への指摘: 同梱の `gh200_env_check.sh` は `#ifdef CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID` で判定しているが、これは enum なので常に偽になり、hostNumaId が -1 と表示される
