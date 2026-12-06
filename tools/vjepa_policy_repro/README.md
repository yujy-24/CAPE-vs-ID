# V-JEPA Policy 官方复现——队友执行指南（2026-11-30）

目标、机制、预注册协议见 `docs/IDvsCAPE_实验记录.md` §二十四（先读再动手）。
本目录是可在任意 Linux/WSL 机器复跑的全部辅助脚本，官方仓库源码零改动。

> **2026-12-07 执行状态更新**：下方分工和单卡默认配置保留为 11-30 的历史计划。用户在中卫二区租用实例完成单卡→四卡 From Scratch 训练（step 21360、exit 0）和四套 LIBERO 闭环评测（**1947/2000=97.35%**，达到预注册 ≥95% 门槛）。评测需应用本仓库记录的相机/任务键、图像类型、±1 夹爪标签和 EGL 设备修正；不能将该成功率描述为未改官方评测代码的结果。详见 [完整原始评测](../../results/vjepa_policy_eval_20261206/README.md)、[远端运行记录](../../docs/VJEPA_POLICY_REMOTE_RUN.md)、[协作者交付说明](../../docs/VJEPA_POLICY_HANDOFF.md)。实际训练配置为单卡 B8×累积16 后四卡 B8×累积4，均全局批128、预测器激活检查点24层；原计划的8层在单卡 B8 下实测 CUDA OOM。

## 分工现状（2026-11-30 定：**训练评测也全在队友机器**，本机=仓库/记录/分析）

| 环节 | 资源需求 | 负责 |
|---|---|---|
| RLDS 下载 | 磁盘 10GB + 网络 | **队友**（dl_all.sh，~30min） |
| RLDS→LeRobot 转换 | CPU + ~8GB RAM，~5h | **队友**（convert_rlds_to_lerobot.py） |
| T5 缓存构建 | 显存 ≥12GB 或 RAM ≥24GB | **队友**（见下） |
| 训练 | GPU（按显存分档，见下） | **队友** |
| 评测 2000 episodes | GPU + robosuite 1.4.1 | **队友** |

> 本机实测 4070 Laptop **8GB**（非 12GB）：0.6B 可训练参数静态开销 ~9.6GB 装不下，本机训练不可行（记录 §24.8）。

**训练档位（队友按显存对号入座，`local_train.sh` 全部参数 env 可覆盖）**：
- **显存 ≥24GB（如 4090）→ 优先官方全量配方，不降档**：
  `NUM_GPUS=1 BATCH_SIZE=8 GRAD_ACCUM=16 MAX_STEPS=21360 ACTIVATION_CHECKPOINTING_BLOCKS=8`
  复现判读带用预注册原版：≥95.0 成功 / 93.0~95.0 方向复现 / <90.0 失败
- **显存 12~16GB → 降配档**：`BATCH_SIZE=2 GRAD_ACCUM=16 GLOBAL_BATCH_SIZE=32 MAX_STEPS=<按吞吐定> ACTIVATION_CHECKPOINTING_BLOCKS=24 NUM_WORKERS=4`，lr 1e-4 不动；判读带降档（候选 ≥90 / 85~90 / <80，与学长确认后生效）
- 冒烟先行：任何档位先 `MAX_STEPS=20` 跑通全链路（loss 有限、无 NaN）再上全量

**T5 缓存构建（队友机器二选一）**：
- RAM ≥24GB：**优先官方 CLI（数值精确）**：
  `python -m vjepa_policy.text_embeddings --dataset-dir <四个转换目录> --cache-dir cache/libero_t5 --model-name <本地t5-v1_1-xxl路径> --device cpu`
- 显存 ≥12GB 但 RAM 不足：`build_t5_cache_local.py`（bf16 编码+fp32 存盘，与官方差 ~1e-3 相对，已记录）

**交付物（回传本机）**：
1. `data/libero_lerobot/` 四目录（~20GB）：网盘/直传/HF 私有 dataset 均可
2. `cache/libero_t5/`（~100MB 小文件，几十个 .pt）：可随数据一起打包
3. 交付前自检：四目录 episodes 总数 = 1,693；每集有 mp4；`meta/tasks.jsonl` 非空

## 环境搭建（一次性）

```bash
bash setup_env.sh          # conda env vjepa-policy: py3.10 + torch2.6.0+cu126 + 官方仓库 pip -e
pip install tensorflow-cpu tensorflow-datasets pytest   # 转换需要
# 官方仓库本体（注意：不能从 Windows 拷贝，行尾会变 CRLF 炸 launcher）：
git clone --branch release https://github.com/breez3young/VJEPA-Policy.git
cd VJEPA-Policy && python -m pytest tests/   # 应 17/17
```

## 数据线（下载→转换→对账）

```bash
bash dl_all.sh             # openvla/modified_libero_rlds -> data/rlds (~9.6GB, hf-mirror 可断点续传)
python convert_rlds_to_lerobot.py --rlds_dir data/rlds --out_dir data/libero_lerobot
```

对账标准（四目录、断点可续、`.conversion_done` 标记）：
- `libero_{10,goal,object,spatial}_no_noops_1.0.0_lerobot` 四目录
- episodes 总数 **1,693**（各套件见官方论文 1,693 replay-filtered demos）
- 每集 `videos/chunk-*/{image,wrist_image}/episode_*.mp4`（**必须是 mp4**，见下方坑 2）
- `meta/tasks.jsonl` 有指令文本（T5 缓存构建的 prompt 来源）

## 权重线

- **云盘直下（推荐，省下载）**：[清华云盘 v-jepa policy 目录](https://cloud.tsinghua.edu.cn/d/fe99fb6fd8664eaa9c40/)，含 `vjepa2_1_vitl_dist_vitG_384.pt`（+`.sha256` 校验文件）与 `rlds.tar`（RLDS 四套件原始数据打包，`tar -xf rlds.tar` 恢复 `rlds/` 目录）。
- encoder 备用直链：`https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt`（5,151,198,524 B；SHA256 `7ea9b7cb4a75d10644a8a8d42cff9e177b10dca8f02173f0eaf2b0bed82838c6`，收到后 `sha256sum` 核对）
- T5-XXL：`bash dl_t5.sh`（44.5GB，仅缓存构建用；构建脚本 `build_t5_cache_local.py` 用 bf16 编码+fp32 存盘，RAM>15GB 的机器可改用官方 CLI 精确版）

## 已踩平的坑（按出现顺序）

1. **CRLF 行尾**：官方仓库经 Windows 拷贝/git autocrlf checkout 后 `set -euo pipefail\r` 报 invalid option。必须在 Linux 内 clone，或全目录 `sed -i 's/\r$//'`。
2. **lerobot 0.3.x 语义变更**：features 声明 `dtype:"image"` 走 PNG 序列路径（外推 110GB 爆盘）；**要 mp4 视频必须显式 `dtype:"video"`**。openpi 旧脚本照抄必踩。
3. **lerobot 0.3.x API**：import 路径 `lerobot.datasets.lerobot_dataset`（非 `lerobot.common.datasets`）；`add_frame(frame, task=...)` 的 task 是独立参数。
4. **内存回收**：两个重活（下载+转换）并行会触发系统内存临界被杀——**串行跑**。转换单进程峰值 ~6GB RAM（TF 地板 ~5GB，不随时间涨）。

## 训练/评测启动

`local_train.sh smoke`（20 步冒烟，实测显存与吞吐）→ 按记录 §二十四.5 的降档原则定 full 参数。
任何对官方代码的改动必须单独记录于实验日志（零容忍条款）。
