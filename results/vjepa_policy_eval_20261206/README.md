# V-JEPA Policy From Scratch：LIBERO 闭环评测

时间：2026-12-06 18:55:53 至 2026-12-07 01:49:53（北京时间）；运行目录：`libero_eval_full_20261206T105553Z/`。训练代码基线为 `breez3young/VJEPA-Policy` 提交 `d0e75c44463f85942f3580813fbcfe904cc0cf15`。评测使用本仓库的 [接口修正脚本](../../tools/vjepa_policy_repro/fix_libero_eval_protocol.py) 所复现的补丁，远端补丁原文见 `patches/libero_eval_protocol.diff`，SHA-256 为 `e58ebaad4343c0e5c80cb5e83e3ccf5240882b9c36ced8588008ea64a55a5aa9`。

## 结果

| 套件 | 成功 / 总数 | 成功率 |
|---|---:|---:|
| LIBERO-Spatial | 487 / 500 | 97.4% |
| LIBERO-Object | 500 / 500 | 100.0% |
| LIBERO-Goal | 483 / 500 | 96.6% |
| LIBERO-10 | 477 / 500 | 95.4% |
| **合计** | **1947 / 2000** | **97.35%** |

`run_status.txt` 为 `exit_code=0`；四个套件的 `.status` 均为 `0`，`summary.txt` 显示 `successful_suites: 4/4`、`worker_failures: 0`。使用 `verify_libero_eval.py` 对四份 `episodes.jsonl` 独立核对：每套件恰好 10 个任务 × 每任务 50 个不同 episode ID，总数、成功数与套件结果文件及总汇总一致；核验输出见 `verification.json`。原始客户端、服务端、runner 日志和逐 episode 记录均保存在本目录。`checksums.sha256` 覆盖本目录采集时的文件；其后新增的说明文件不在该清单内。

评测协议：40 任务 × 50 episode、seed 7、`replan_steps=16`、`frame_stride=4`、EGL、四套并行，`RECORD_VIDEO=0`。使用训练的 21,360 步检查点及其 `dataset_stats.json`、V-JEPA 2.1 编码器和 40 条 128-token T5 指令缓存。权重二进制仍在租用共享盘，未进入 Git；完整交付清单见 [协作交付说明](../../docs/VJEPA_POLICY_HANDOFF.md)。

仓库预注册门槛为总成功率 ≥95.0%，本次 97.35% 达到该门槛。官方论文 From Scratch LIBERO 报告值为 97.25%，本次高 0.10 个百分点。该数值接近不等于逐字节复现：单卡到四卡续训未恢复 AdamW 动量和精确数据位置；本次训练从自转换的 RLDS 数据出发，并对评测客户端字段、图像输入、夹爪映射及容器 EGL 设备选择做了必要修正。其他评测设置与本仓库记录的协议一致。结果仅代表干净 LIBERO 闭环；环境扰动和 CAPE/ID 新架构对比尚未完成。
