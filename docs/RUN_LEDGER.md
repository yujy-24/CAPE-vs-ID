# 跨机器运行记录

每次训练至少记录两次事件：**启动时**提交 `started`（运行 ID、机器、代码版本、输入版本、命令和目标日志路径）；**结束时**提交 `completed`、`failed` 或 `interrupted`，附检查点校验、原始训练日志和评估结果。结束状态必须以进程退出及产物检查为依据；评估可追加 `evaluated` 事件。不同机器重建的输入要记录哈希，不能只凭数据集名称或窗口数量判断一致。

| 时间（UTC+8） | 运行 ID | 事件 | 可核查内容 |
|---|---|---|---|
| 2026-11-25 17:02:27 | `id_seed43_20261125_remote` | `started` | [配置](../results/id_seed43_20261125/config.jsonl)，源码 `a46f93be98064ac39d8b3cd3f0ebb72ced17d9c4`，RTX 4090，`train.py --arm id --seed 43 --tag _seed43` |
| 2026-11-25 17:08:44 | `id_seed43_20261125_remote` | `completed` | 20,000 步；[训练日志](../results/id_seed43_20261125/train.log)、[逐步指标](../results/id_seed43_20261125/metrics.jsonl)、[检查点校验](../results/id_seed43_20261125/checksums.sha256) |
| 2026-11-25 17:09:12 | `id_seed43_20261125_remote` | `evaluated` | [验证日志](../results/id_seed43_20261125/eval.log)：9,950 对，R² −0.0404，MAE 0.2033；随后核验两机权重一致 |
| 2026-11-25 17:39:19 | `id_seed43_20261125_remote` | `verified` | 本机核对（见下方哈希注记）：encoder 两机逐字节一致 ⇒ 跨种子比较有效；manifest 字节差异仅涉 cape 辅助列，不影响 id 臂 |
| 2026-11-25 19:05:50 | `id_shuf_20261125_remote` | `started` | [开始时间](../results/id_shuf_20261125/started_at.txt)、[训练配置](../results/id_shuf_20261125/config.jsonl)；源码 `a46f93be98064ac39d8b3cd3f0ebb72ced17d9c4` |
| 2026-11-25 19:12:14 | `id_shuf_20261125_remote` | `completed` | `train_exit=0`，20,000 步；[状态](../results/id_shuf_20261125/status.txt)、[训练日志](../results/id_shuf_20261125/train.log)、[逐步指标](../results/id_shuf_20261125/metrics.jsonl)、[检查点校验](../results/id_shuf_20261125/checksums.sha256) |
| 2026-11-25 19:13:54 | `id_shuf_20261125_remote` | `evaluated` | [评估日志](../results/id_shuf_20261125/eval.log)：9,950 对，R² −0.1182，MAE 0.2167 |
| 2026-11-25 19:47:08 | `id_l1_20261125_remote` | `started` | [开始时间](../results/id_l1_20261125/started_at.txt)、[配置](../results/id_l1_20261125/config.jsonl)；源码 `a46f93be98064ac39d8b3cd3f0ebb72ced17d9c4` |
| 2026-11-25 19:53:32 | `id_l1_20261125_remote` | `completed` | `train_exit=0`，20,000 步；[状态](../results/id_l1_20261125/status.txt)、[训练日志](../results/id_l1_20261125/train.log)、[逐步指标](../results/id_l1_20261125/metrics.jsonl)、[检查点校验](../results/id_l1_20261125/checksums.sha256) |
| 2026-11-25 19:53:52 | `id_l1_20261125_remote` | `evaluated` | [评估日志](../results/id_l1_20261125/eval.log)：9,950 对，R² −0.1804，MAE 0.1997 |

| 2026-11-26 01:09:13 | `cape_noswap_20261126_local` | `interrupted` | step ~5100/20000 被 Claude Code 内存压力回收器终止（系统级空闲期内存紧张，非训练错误；第二次发生，前次为 cache 构建）。终检点未写出，重启须从头。待用户释放内存后重启 |

| 2026-11-26 01:09:37 | `cape_noswap_20261126_local_r2` | `started` | 同 `cape_noswap_20261126_local`（从头重跑，用户释放内存后）；源码 `88961fd`，本机 RTX 4070，日志 `cache_v3/ckpt/cape_noswap_train.log` |

| 2026-11-26 02:44:14 | `cape_noswap_20261126_local_r2` | `completed` | train_exit=0，20,000 步 88.9min；[训练日志]..\..\cache_v3\ckpt\cape_noswap_train.log（不入 git）、逐步指标 metrics.jsonl |
| 2026-11-26 02:44:14 | `cape_noswap_20261126_local_r2` | `evaluated` | 检索 Hit@1 **0.2533** / Hit@5 0.5407 / MRR 0.3896 vs 主力 0.1920——反向显著 +6.1pt，H3-cape 不成立；详见实验记录·十六（终） |

**哈希核对注记（2026-11-25 17:39，本机 WSL）**：
- **encoder 一致**：本机 `/home/yjy/LaWAM/weights/dinov3-vitb16-pretrain-lvd1689m/model.safetensors`（342,662,192 B）SHA-256 = `9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b`，与远端 ModelScope 文件完全相同。`encoder_sha256_matches_hugging_face_main: false` 仅表示与 HF 当前 main 文件字节不同，差异原因尚未验证，**不是两机差异**——seed 42（本机）与 seed 43（远端）特征出自同一份权重，`comparison_status` 可从 `provisional_encoder_checksum_mismatch` 升级为有效。
- **manifest 字节不同、实质等价**：本机 `cache_v3/manifest.parquet` SHA-256 = `d9cffd6a…` ≠ 远端 `358078aa…`；窗口数一致（7,993/995，dropped 0），差异位于 t1/t2/rand 辅助列与序列化元数据（两机 numpy/pyarrow 版本不同的 seeded 抽样漂移）。id 臂训练与探针**不读这些列**（cape 配对专用），故 id 两种子对比不受影响；若日后跨机跑 **cape** 臂，须先统一 manifest 哈希。

| 2026-11-26 00:27:22 | `cape_noswap_20261126_local` | `started` | `train.py --arm cape --no-swap --tag _noswap`（源码 HEAD 见下一提交），本机 RTX 4070，日志 `cache_v3/ckpt/cape_noswap_train.log`（不入 git） |

| 2026-11-26 16:49:45 | `id_clean_diagnostic_20261126_remote` | `started` | 远端 RTX 4090，用 `diagnose_id.py` 对 ID seed 43 检查点做只读诊断；同任务未见 episode 与留出任务，日志位于 `cache_v3/diagnostics/id_clean_20261126/`；结果和退出状态待回填 |
| 2026-11-26 17:03:47 | `id_clean_diagnostic_20261126_remote` | `completed` | `diagnostic_exit=0`；[最终原始报告](../results/id_clean_diagnostic_20261126/report.json)、[执行日志](../results/id_clean_diagnostic_20261126/run.log)、[校验和](../results/id_clean_diagnostic_20261126/checksums.sha256)；同任务新 episode R² 0.7447（26 集、9 个任务），留出任务 R² −0.0405，方法限制见实验记录·十八 |

下一次启动训练时，先在此表追加并提交 `started` 行；跑完或中断后再提交最终事件及原始产物。运行详情与已知限制见 [ID seed 43 记录](../results/id_seed43_20261125/README.md)。

## V-JEPA Policy 租用实例运行（2026-12-01 至 12-02）

详细路径、配置、数据处理差异及待核验项见 [V-JEPA Policy 远端运行记录](VJEPA_POLICY_REMOTE_RUN.md)。这一阶段来自用户粘贴的终端输出，远端原始日志尚未入 Git；下表将“用户报告的进度”与“已核验的完成状态”分开。

| 时间（UTC+8） | 运行 | 事件 | 证据/状态 |
|---|---|---|---|
| 12-01 02:58–03:46 | 单卡早期尝试 | `failed` | 首次缺 QUANTILE `q01/q99`；随后 B8、激活检查点 8 层 CUDA OOM；两次冒烟和误启动的正式训练均 `exit_code=1`，无有效训练进展。 |
| 12-01 10:07–10:14 | 单卡 20 步冒烟 | `completed` | B8×累积16、预测器激活检查点 24 层；`exit_code=0`、`checkpoint_step000020.pt` 2,408,915,950 字节。 |
| 12-01 10:38 | 单卡 21,360 步正式训练 | `started` | 官方提交 `d0e75c4`、seed 7、全局批128；12-02 09:17 用户贴出 step 4720、loss 0.3659。改配前最后检查点与停止状态待回传。 |
| 12-02 09:47–09:50 | 四卡 20 步冒烟 | `training-loop-finished` | 4×B8×累积4；日志为 `training finished at step=20`，但 `exit_code` 和检查点文件未贴出。 |
| 12-02 09:59 启动；15:22 观测 | 四卡 21,360 步续训 | `started; progress observed` | `runs/full_4gpu_seed7_20261202T015921Z`，step 8000 loss 0.3483、cos_sim 0.9018，检查点约 2.3G、SHA-256 `262b0471eb14cb71fa94f1ba0a03f3cac98ec1f36f61451095c0442510b3b627`（[用户现场摘录](../results/vjepa_policy_remote_20261202/step8000_evidence.txt)）；已观测 step 8170 loss 0.3442、cos_sim 0.9061，区间速度约 0.215 step/s。 |
| 12-03 08:14:13 | 同一四卡续训 | `completed: training + artifacts verified` | 从单卡 `checkpoint_step004000.pt` 恢复，`[resume] ... at step=4000`；日志显示 step 21360 完成，`exit_code=0`（[训练摘录](../results/vjepa_policy_remote_20261202/final_training_evidence.txt)）。最终 `checkpoint_step021360.pt` 约 2.3G，SHA-256 `3498971cd364028a061cedd4d48eec1b91fc65190e702812c4ebac9693b889d6`；`dataset_stats.json` SHA-256 `0369d5aaf44f0c050a4610a10a8db0d13801c9dd8f3880f50d3570a8e1161a4d`（[产物摘录](../results/vjepa_policy_remote_20261202/final_artifacts_evidence.txt)）。尚无闭环评测。 |

四卡续训会重置 AdamW 动量和数据流位置；日志 `step/s` 在恢复后初期虚高。当前训练与最终产物摘要已核验；闭环评测后补记 `evaluated`。

## V-JEPA Policy LIBERO 闭环评测（2026-12-06）

使用同一 21,360 步检查点、统计文件和编码器；四卡实例，先对 `libero_spatial` 做 10 episode 冒烟。详细接口修正与日志目录见 [远端运行记录](VJEPA_POLICY_REMOTE_RUN.md)。

| 时间（UTC+8） | 运行 ID | 事件 | 可核查内容 |
|---|---|---|---|
| 17:59–18:19 | 前四次 10-episode 冒烟 | `failed` | 依次暴露 PyArrow/NumPy 运行时冲突、仿真端缺 `easydict`/`gym`、相机键不匹配、NumPy 图像与服务端张量假设不匹配；均未形成完整评测结果。失败目录和原始日志保存在远端 `runs/libero_eval_smoke_*`。 |
| 18:21:44–18:32:12 | `libero_eval_smoke_20261206T102144Z` | `completed: smoke` | 修复依赖与评测请求协议后，服务端和仿真完整运行 10/10 episode，`exit_code=0`；成功 **2/10=20%**。评测专用源码差异已保存为远端 `patches/libero_eval_protocol.diff`，复现脚本见 [`fix_libero_eval_protocol.py`](../tools/vjepa_policy_repro/fix_libero_eval_protocol.py)。 |
| 18:35:48–18:42:59 | `libero_eval_smoke_20261206T103548Z` | `completed: smoke` | 同一 10 个 episode，修正夹爪输出映射后 `exit_code=0`、**9/10=90%**；仅 task 6 失败。该冒烟只验证评测链路，不作为正式成功率。 |
| 18:44:05 | `libero_eval_full_20261206T104405Z` | `started` | 4×RTX 4090 并行四套 LIBERO；每任务 50 次，共目标 2,000 episode，视频关闭。远端 tmux `libero_eval_full_4gpu` 与四套 runner 日志已出现；最终退出码、覆盖数和成功率待任务结束核验。 |
| 18:47:07 | 同一首次四卡全量 | `interrupted` | 后三套客户端因 MuJoCo/robosuite 的 EGL 设备编号与 `CUDA_VISIBLE_DEVICES` 映射冲突，尚未形成完整四套结果；主动中断，`exit_code=130`。不得计为正式评测。 |
| 18:52:31–18:55:16 | `libero_eval_probe_20261206T105231Z` | `completed: four-suite probe` | 仿真客户端共用此容器唯一的 EGL 设备 0；四个策略服务仍各用一张 GPU。四套各 1 task×1 trial 均计入，`exit_code=0`、`successful_suites: 4/4`、`worker_failures: 0`。 |
| 18:55:53 | `libero_eval_full_20261206T105553Z` | `started` | 修正评测接口后的新四卡全量运行，tmux `libero_eval_full_4gpu_v2`；目标 40×50=2,000 episode，视频关闭。远端 `patches/libero_eval_protocol.diff` SHA-256 `e58ebaad4343c0e5c80cb5e83e3ccf5240882b9c36ced8588008ea64a55a5aa9`。完成状态及成功率待用户后续核验。 |
| 12-07 01:49:53 | `libero_eval_full_20261206T105553Z` | `evaluated` | 退出码 0、四套均 exit 0、每套 500/500 episode、每任务 50/50；Spatial 487/500、Object 500/500、Goal 483/500、LIBERO-10 477/500，**合计 1947/2000=97.35%**。原始全套日志和逐 episode 记录见 [结果目录](../results/vjepa_policy_eval_20261206/)，[独立覆盖核验](../results/vjepa_policy_eval_20261206/verification.json)。达到预注册 ≥95% 干净 LIBERO 门槛；评测接口补丁及续训偏离见 [远端记录](VJEPA_POLICY_REMOTE_RUN.md)。 |
