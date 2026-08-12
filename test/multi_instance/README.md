# Image compositor 双实例 Legion 集成测试

这个测试用于证明两个 **partition-backed** `ImageReduction` 对象可以在同一
Legion runtime/context 中同时存活、提交相互独立的工作，并且一个对象析构后
另一个对象仍可继续工作。它不依赖 RHST/S3D，也不会重编 Legion、Realm 或
Terra。

## 主门禁覆盖范围

测试固定使用两个 2 次幂 layer count，避免把已有的非 2 次幂 reduction
算法问题混进多实例验收：

| 实例 | layer | 图像尺寸 | simulation partition | compositing 配置 |
|---|---:|---:|---|---|
| A | 4 | 257 x 129 | 2 x 2 x 1，按 world-space 正序分块 | depth=0，blend `CONSTANT_COLOR/CONSTANT_COLOR/ADD`，orthographic |
| B | 2 | 193 x 97 | 1 x 2 x 1，颜色到 world-space 反序映射 | depth=0，blend `ONE/ONE/MAX`，perspective |

A 的 constant color 为 `(0.5, 0.25, 0.125, 0.5)`；四层平衡树逐通道
reference 是 `c^2 * sum(layer[0..3])`。B 的两层 reference 是逐通道 max。
两种运算都对 source/destination 交换对称，因此不同 camera/KD flip 不会让
reference 含糊；同时 depth=0 保证 production 实际进入 blend slow path，而非
被 depth short-circuit。B 还设置了一个不同的 constant color，即使其 blend
factor 不使用该颜色，也可防止 setter 意外改写 A 的实例配置。

验收顺序如下：

1. A/B 都构造完成并同时存活。
2. A frame 0 与 B frame 0 的 render/reduce pipeline 全部先提交，中间不调用
   `wait_all_results()` 或 `Future::get_result()`。
3. 两个 pipeline 都已 outstanding 后，才统一等待各自最后 reduction level，
   再提交 A/B verify 并读取 future；逐像素检查 RGB/A/Z/userdata，任何错误都
   使进程非零退出。这给 verifier 一个明确的 composite 完成边界，同时不牺牲
   A/B render/reduction 的并发窗口。
4. 等待 execution fence 后析构 A。
5. B frame 1 再次 render/reduce/verify，并再次逐像素检查；成功才打印唯一
   marker `MULTI_INSTANCE_TEST_PASS`。
6. Legion Prof 检查器把 `legion_prof_ops.tsv` 的 provenance 与
   `tsv/Proc_*.tsv` 的 `op_id`/执行区间关联，要求 A/B render task 在不同
   processor 上有正时间交叠。它还同时要求 operation description 与 processor
   title 都是 `multi_instance_render`，排除继承 render provenance 的 Legion
   refinement/close operation。这样不会把运行时内部工作或“仅异步提交”误判为
   render 并行执行。

为减少短任务造成的时序抖动，frame 0 的每个 render point task 在写完像素后
有一个有界 30 ms `steady_clock` CPU-work window；它不改变像素数据，也没有
跨 launch barrier，因此不会因为 mapper 资源不足形成无限等待。frame 1 没有
这段测试专用工作。结合不同 processor 的 Prof active interval，这证明的是
实际 CPU execution overlap，而不仅是 sleeping 或异步提交。

目前 compositor 的 composite launch 没有 per-instance provenance，因而 Prof
无法可靠区分 `composite_task` 属于 A 还是 B。`check_legion_prof_overlap.py`
支持 `--left/--right` 标签和 `--task-title-prefix`；如果 production API 后续把
实例标签传入每层 composite launcher，可指定 composite task title prefix 增加
第二道 composite overlap 门禁，而无需改检查器。主测试当前严格证明 A/B
partition-backed render 的真实执行交叠，并
通过逐像素结果和 A 析构后的 B frame 1 验证 compositor 状态隔离。

3/5 layers 应作为独立 expected-fail/后续算法门禁；它们不属于本测试的
multi-instance 主门禁。

## 三层验收，不要混淆

- **compile-only**：目标 `image_compositor_multi_instance_test` 成功链接。这只
  说明接口与已有 Legion build 匹配，不代表 runtime 正确。
- **独立 Legion integration**：运行脚本得到零退出、PASS marker、三次严格
  verify（A0/B0/B1）以及 Prof overlap PASS。这是本目录负责的门禁。
- **Frontier ShellD end-to-end**：仍需单独运行 RHST/ShellD visualization。
  `-t 40` 不会到 visualization timestep；至少用 `-t 120`（目标 `-t 200`），
  并同时要求 `Program finished normally, goodbye!` 和 visualization timestep
  生成的 PNG。独立集成测试不能替代这一级验收。

## 构建

在已经配置好的 special build 中只构建 compositor 主库和测试目标：

```bash
LEGION_DIR="$PWD/legion" LG_RT_DIR="$PWD/legion/runtime" \
cmake -S image-compositor -B image-compositor/build \
  -DIMAGE_COMPOSITOR_BUILD_TESTS=ON \
  -DBUILD_WITH_CUDA=OFF \
  -DIMAGE_COMPOSITOR_LEGION_BUILD="$PWD/legion/language/build" \
  -DIMAGE_COMPOSITOR_ROCM_ROOT=/opt/rocm-7.1.1
cmake --build image-compositor/build \
  --target image_compositor_multi_instance_test -j 16
```

测试直接链接 `IMAGE_COMPOSITOR_LEGION_BUILD/lib` 中已有的 `liblegion` 和
`librealm`。它不会调用 Legion 的 build system。

## Frontier 运行与 Prof 门禁

先进入一个 Frontier allocation，并由调用者加载本 checkout 的环境。例如在
父仓库根目录执行 `source env.sh`，然后：

```bash
image-compositor/test/multi_instance/run_frontier.sh \
  --build-dir image-compositor/build
```

脚本默认使用 8 个 Legion CPU processors，保留 raw profile、解析后的 TSV、
程序日志和 overlap 结论，并在结尾打印 artifact 目录。若指定
`--artifact-dir`，目标目录必须不存在，以防覆盖另一轮结果。
runner 在执行测试前设置 `ulimit -c 0`，因此门禁失败不会产生数 GB 的 core
文件；需要 core 的交互式调试应绕过 runner、直接运行 binary，并自行设置限制。
runner 优先使用同一 Legion checkout 已构建的 Rust profiler
`legion/tools/legion_prof_rs/target/release/legion_prof legacy` 导出 TSV；它与当前
runtime 写出的、包含 `LEGION_VERSION` 第二行的 binary profile 格式匹配。仅当
Rust 工具不存在且 raw log 是旧 preamble 时才回退到 Python profiler；当前格式
缺 Rust 工具会明确失败，而不会把 parser 不兼容误报成 overlap 失败。
这个单进程测试显式使用 `-ll:networks none`；它只需要 Realm loopback network，
不会因 special build 中启用的 GASNet/OFI backend 而要求多节点网络初始化。
脚本内置父仓库 Frontier launcher 已使用的 GASNet/OFI 默认值，但所有这些
环境变量都允许调用者预先覆盖。

只检查已有 Legion Prof 输出时：

```bash
python3 image-compositor/test/multi_instance/check_legion_prof_overlap.py \
  /path/to/legion_prof
```

缺 provenance、缺执行区间、同 processor 伪交叠或交叠时间不足都会非零退出。
