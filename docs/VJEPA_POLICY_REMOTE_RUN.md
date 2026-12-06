# V-JEPA Policy 租用实例运行记录（2026-12-03）

本页记录用户在中卫二区租用实例上执行的 From Scratch 复现。时间均为北京时间（UTC+8）。证据来自本次聊天中粘贴的终端输出；远端完整训练日志及闭环评测尚未回传。已观察到的训练损失不能当作任务成功率。

## 数据、代码与复现偏离

- 官方代码固定提交 `d0e75c44463f85942f3580813fbcfe904cc0cf15`，训练入口为 `scripts/train_vjepa_policy_fresh_packed48.sh`；未报告对官方源码的改动。租用实例上的辅助脚本尚未纳入本仓库。
- 清华云盘 `rlds.tar` 在远端解包后转换为四套 LeRobot 目录。仓库原转换脚本的 `state/actions` 等输出字段与官方加载器的 `observation.state/action` 不匹配；远端复制脚本并只改八处输出键，保留 `fps=10` 与转换逻辑。用户粘贴的改后脚本 SHA-256：`44a87d4ce5edf866f79a69e0cbd94cf1caee4c83f33b31bcbf3aff92266fe4dd`。原始包哈希、四套转换文件清单及与合作者成品的逐文件比对待回传。
- 转换首次在保存第一集视频时失败：LeRobot 0.3.3 对 PyAV 19 返回的 `AVRational` 调用 `int()`；指导固定 PyAV 16.1.0 后续跑。最终 `pip freeze` 待回传。
- T5 使用 `google/t5-v1_1-xxl` revision `3db67ab1af984cf10548a73467f0e5bca2aaaeb2`，官方 CPU CLI、128 token；用户报告 40/40 个任务 prompt 编码完成，缓存文件计数 40。完整 T5 权重载入仅编码器时的 `lm_head.weight UNEXPECTED` 提示未阻断缓存生成。
- 首次训练加载因 LeRobot 元数据没有 `q01/q99` 而失败。远端新增 `cache/libero_quantile_stats.json`，按四套数据分别求逐维 1%/99% 分位数，再取跨套件最小 `q01` 和最大 `q99`；通过 `DATASET_STATS` 传入训练器。该统计方法和产物哈希待与合作者核对。
- 视觉编码器路径为 `weights/vjepa2_1_vitl_dist_vitG_384.pt`；仓库预期 SHA-256 为 `7ea9b7cb4a75d10644a8a8d42cff9e177b10dca8f02173f0eaf2b0bed82838c6`，远端实际校验输出待回传。

## 运行时间线

| 时间 | 运行 | 状态与证据 |
|---|---|---|
| 12-01 02:58–02:59 | 单卡冒烟 1 | `smoke_seed7_20261130T185848Z`，`exit_code=1`；缺 QUANTILE 所需 `q01/q99`，未进入参数更新。 |
| 12-01 03:42–03:43 | 单卡冒烟 2 | `smoke_seed7_20261130T194254Z`，已传 `--dataset-stats`，`exit_code=1`；B8、预测器激活检查点 8 层时动作专家前向 CUDA OOM，进程占 23.62/23.64 GiB。 |
| 12-01 03:45–03:46 | 单卡正式运行误启动 | `full_seed7_20261130T194509Z`，同样 OOM，`exit_code=1`，没有有效训练进度。 |
| 12-01 10:07–10:14 | 单卡 20 步冒烟 | `smoke_seed7_20261201T020726Z`；1×RTX 4090、B8×累积16、全局批128、预测器 24 层激活检查点，`exit_code=0`，保存 `checkpoint_step000020.pt`（2,408,915,950 字节）。末步 W&B 摘要：loss 1.48341、action 0.90526、world 0.57816、cos_sim 0.5253。 |
| 12-01 10:38 | 单卡正式训练启动 | 目标 21,360 步，seed 7，1×RTX 4090、B8×累积16、全局批128、激活检查点 24 层、每 4,000 步保存。远端目录由 `runs/latest_full.txt` 指向。 |
| 12-02 09:17 | 单卡进展 | 用户贴出 step 4720/21360：loss 0.3659（world 0.3086、action 0.0573），cos_sim 0.8941，lr 9.22e-05，日志速度约 0.06 step/s；cgroup 49.6/60 GiB、GPU 峰值日志 14.3 GiB。 |
| 12-02，时刻待补 | 原实例改配 | 从单卡调整为 4×RTX 4090、240GB RAM；新实例识别四张卡，原共享盘仍显示 150G、已用 117G、余 34G，归一化统计文件可见。单卡最后检查点路径、步数、哈希及停止状态待核对。 |
| 12-02 09:47–09:50 | 四卡 20 步冒烟 | `smoke_4gpu_seed7_20261202T014727Z`，4×B8×累积4，目标20步；日志显示 `training finished at step=20`。用户尚未贴出 `exit_code` 和检查点核验。退出时 NCCL 进程组清理警告不等于训练失败。 |
| 12-02 09:59 启动；12-03 08:14 结束 | 四卡正式续训 | 运行目录 `runs/full_4gpu_seed7_20261202T015921Z`。从单卡 `full_seed7_20261201T023805Z/checkpoint_step004000.pt` 恢复，日志明确显示 `[resume] ... at step=4000, lr=9.49e-05`。15:08:55 的 step **8000/21360**：loss **0.3483**（world 0.2927、action 0.0557），cos_sim 0.9018，grad_norm 0.440，lr 7.39e-05；约 2.3G 的 `checkpoint_step008000.pt` 已在远端列出并计算 SHA-256，见下方。15:22 的 step 8170：loss **0.3442**（world 0.2873、action 0.0569），cos_sim 0.9061，grad_norm 0.281，lr 7.27e-05；cgroup 44.1/240 GiB、rank0 进程树 RSS 21.2 GiB（峰值 21.4）、GPU0 日志峰值 16.6 GiB。相邻日志 step 8110→8170 用时 279 秒，真实区间吞吐约 **0.215 step/s**。最终 `status.txt` 为 `exit_code=0`，日志为 `[done] training finished at step=21360`；**训练循环已完成**，最终检查点与运行目录统计文件已在持久共享盘列出并计算 SHA-256，闭环评测未开始。 |

## 续训解释及待做

四卡方案使用每卡 B8×累积4，保持全局批128。固定提交的 `--resume` 恢复 predictor/action expert、全局步数及学习率调度，**不恢复 AdamW 动量或精确的数据读取位置**。官方文档对此描述与固定代码不一致，复现记录以代码为准。

四卡续训时日志的 `step/s` 是 `self.global_step / 本次启动后秒数`，分子含旧训练步数，初期虚高；真实速度应使用相邻日志行的步数差和时间差。15:17:30 的 step 8110 到 15:22:09 的 step 8170，共 60 步/279 秒 ≈ **0.215 step/s**；同段日志显示的 `0.43→0.42 step/s` 仍受续训公式影响。相对旧单卡约 0.06 step/s，这一短窗口约为 3.6 倍，不能保证整程保持该倍率。当前没有闭环成功率：10-episode 评测冒烟、完整 2,000-episode LIBERO 评测和扰动测试均未见完成证据。

**第 8000 步检查点核验（12-02 用户现场终端输出）**：路径为 `runs/full_4gpu_seed7_20261202T015921Z/checkpoint_step008000.pt`；`ls -lh` 显示约 2.3G、修改时间 12-02 15:08；`sha256sum` 返回 `262b0471eb14cb71fa94f1ba0a03f3cac98ec1f36f61451095c0442510b3b627`。对应的 15:08:55 训练日志行保存于 [原始摘录](../results/vjepa_policy_remote_20261202/step8000_evidence.txt)。这证明用户报告的文件存在并有可追溯摘要；尚未独立读取 checkpoint payload。

**最终训练完成证据（12-03 用户现场终端输出）**：[原始摘录](../results/vjepa_policy_remote_20261202/final_training_evidence.txt)包含 09:59:21 启动、从 step 4000 恢复、08:14:09 完成 step 21360、08:14:13 `exit_code=0`。从恢复的第 4000 步到 21,360 步共执行 17,360 次更新，四卡运行约 22 小时 15 分钟；按墙钟时间粗算约 0.217 step/s。W&B 终端摘要显示 `train/loss_world 0.24514`、`train/lr 0`，但当前摘录没有最终完整损失/成功率。退出时的 NCCL `destroy_process_group()` 警告发生在训练完成之后，未改变退出码。

**最终产物校验（12-03 用户现场终端输出）**：[原始摘录](../results/vjepa_policy_remote_20261202/final_artifacts_evidence.txt)列出持久共享盘中的 `checkpoint_step021360.pt`（约 2.3G，12-03 08:14，SHA-256 `3498971cd364028a061cedd4d48eec1b91fc65190e702812c4ebac9693b889d6`）及同一运行目录的 `dataset_stats.json`（1.7K，12-02 10:00，SHA-256 `0369d5aaf44f0c050a4610a10a8db0d13801c9dd8f3880f50d3570a8e1161a4d`）。共享盘总 150G、已用 131G、可用 20G。记录的是用户远端终端计算的摘要；仓库未上传 2.3G 权重，也未独立反序列化最终检查点。

关机前远端核验使用以下**逐行**命令，不把多行一次粘到可能转义的终端：

```bash
BASE=/root/shared-nvme/vjepa_policy
RUN_DIR=$(cat "$BASE/runs/latest_full_4gpu.txt")
cat "$RUN_DIR/status.txt"
ls -lh "$RUN_DIR/checkpoint_step021360.pt" "$RUN_DIR/dataset_stats.json"
sha256sum "$RUN_DIR/checkpoint_step021360.pt" "$RUN_DIR/dataset_stats.json"
df -h /root/shared-nvme
```

第 8000 步哈希、实际恢复步数和最终产物哈希已补记。训练完成但闭环评测尚未开展；后续先做 10-episode 评测冒烟，再做预注册的完整 2,000-episode LIBERO 评测，并另测扰动场景。

> **状态更新（2026-12-07）**：下方 12-06 冒烟过程为历史记录。完整 2,000 episode 评测已经完成；结果见本页末尾和[原始评测目录](../results/vjepa_policy_eval_20261206/README.md)。

## 2026-12-06：LIBERO 闭环评测环境与冒烟（进行中）

用户授权通过密码 SSH 登录租用实例排查；密码未写入仓库。评测继续使用训练好的 `checkpoint_step021360.pt` 与匹配的 `dataset_stats.json`，未改模型权重。官方代码仍固定 `d0e75c4`；为打通官方客户端与服务端协议，远端工作副本已产生**评测专用**源码 diff，备份及 `git diff` 存在 `/root/shared-nvme/vjepa_policy/patches/`，可由 [复现脚本](../tools/vjepa_policy_repro/fix_libero_eval_protocol.py) 对固定提交重新生成。

- 策略服务环境：先前把 `.[serving,libero]` 装入训练 `.venv`，令 NumPy 降至 1.26.4，而 PyArrow 26.0.1 在导入时要求 NumPy ≥2。首次冒烟 `libero_eval_smoke_20261206T095959Z` 在服务端导入阶段失败，`exit_code=1`、0 episode。因 `openpi-client 0.1.2` 要求 NumPy <2，将策略环境固定为 **NumPy 1.26.4 + PyArrow 17.0.0**；`pip check` 与 `PolicyServingConfig/VJEPAPolicyServing` 导入通过。仿真客户端单独使用 `.venv-libero`。
- 第二次冒烟 `libero_eval_smoke_20261206T101314Z`：服务端通过 `/healthz`，客户端导入 LIBERO 场景缺 `easydict`，`exit_code=1`、0 episode。仅在仿真环境补装 `easydict==1.9`；随后又发现缺 `gym`，补装 `gym==0.25.2`，`OffScreenRenderEnv` 导入通过。
- 第三次冒烟 `libero_eval_smoke_20261206T101556Z`：服务端与客户端连接，首个推理请求报 `KeyError: 'observation.images.image'`，`exit_code=1`、0 完成 episode。训练检查点与服务端使用规范键，官方 LIBERO 客户端却发送 `observation/image`、`observation/state`。远端仅将请求中相机当前/过去帧、状态共五个键映射到规范键；还将 `prompt` 改为服务端读取的 `task: [description]`。
- 第四次冒烟 `libero_eval_smoke_20261206T101838Z`：客户端发送 `uint8` HWC NumPy 图像，服务端 `_to_uint8_hwc` 只接受 PyTorch CHW 浮点张量，首请求报 `AttributeError: 'numpy.ndarray' object has no attribute 'float'`，`exit_code=1`、0 完成 episode。远端服务端增加 NumPy `uint8` HWC 分支，保持像素不变；原张量分支保留。远端源码仅改评测接口，**无训练重跑**。
- 第五次冒烟 `libero_eval_smoke_20261206T102144Z`：服务端成功响应推理，客户端完整完成 10/10 episode；`exit_code=0`，`libero_spatial` **2/10=20%**，任务 0、6 成功。说明端到端评测链路已通，但表现远低于预注册复现目标，不能立即将 2,000 episode 正式评测当作常规收尾。
- 进一步核查训练输入与服务端动作接口：四套转换后的训练 Parquet 的夹爪动作均为 **−1/+1**，示例 episode 在动作从 −1 切到 +1 后，两指位置从约 ±0.04 向 0 收拢，支持 −1=张开、+1=闭合。`dataset_stats.json` 的动作最后一维 `q01=-1, q99=+1`。官方服务端 `to_env_action()` 却执行 `g_env=1−2g_model`，这是针对 0/1 训练标签的映射；对本次 −1/+1 标签会翻转夹爪方向。远端仅移除该映射，保留 `np.sign` 二值化和其他动作处理；静态检查输入 `[-1,+1]` 输出 `[-1,+1]` 通过。**这是按本次实际数据口径修复评测接口，不改变权重。**
- 第六次冒烟 `libero_eval_smoke_20261206T103548Z` 于 18:42:59 结束：与第五次同一检查点、seed、任务、仿真设置，只改夹爪输出映射；`exit_code=0`，10/10 episode 均计入，**9/10=90%**，仅 task 6 失败。与同一 10 个任务、未修正映射的 2/10 相比提高 7 个成功 episode，支持夹爪标签口径是主要接口错误。10 个 episode 只用于验证链路，不能代表正式 2,000 episode 成功率。原始汇总保存在远端 `runs/libero_eval_smoke_20261206T103548Z/summary.txt`。
- 四卡正式评测 `libero_eval_full_20261206T104405Z` 于 18:44:05 启动，远端 `tmux` 会话 `libero_eval_full_4gpu` 正在运行；`EVAL_SUITES=libero_spatial,libero_object,libero_goal,libero_10`、`EVAL_GPUS=0,1,2,3`、每任务 50 次、seed 7、replan 16、stride 4、EGL、`RECORD_VIDEO=0`。四个 suite 的 runner 日志文件已创建，最终 `run_status.txt`/`summary.txt` 待结束后核验。训练权重未修改；正式评测使用上述评测接口补丁。

**18:47 修订：第一次四卡正式评测已主动停止**，`exit_code=130`，不计入正式结果。实际检查显示 `libero_object/goal/10` 客户端导入 MuJoCo 时因 `MUJOCO_EGL_DEVICE_ID` 与 `CUDA_VISIBLE_DEVICES` 映射不一致失败；只有 spatial 开始运行。官方启动器给每个客户端只暴露单张卡并传物理卡号 1/2/3，MuJoCo 在该客户端只见设备 0；单把 ID 改为 0 又被 robosuite 检查拒绝，因为 0 不在原 `CUDA_VISIBLE_DEVICES=1/2/3` 内。进一步实测本容器的 MuJoCo EGL 仅枚举**一个**渲染设备（0），尽管四张计算卡可见。因此远端评测启动器仅对仿真客户端设 `CUDA_VISIBLE_DEVICES=0,1,2,3` 且 `MUJOCO_EGL_DEVICE_ID=0`，四个策略服务仍按 0/1/2/3 分卡。`EGL0_IMPORT_OK` 已通过。

四套并行短检查 `libero_eval_probe_20261206T105231Z` 于 18:52:31–18:55:16 运行，`exit_code=0`；四套各完成 1/1 episode、`successful_suites: 4/4`、`worker_failures: 0`，总体 4/4。这仅验证四卡服务和同一 EGL 设备上的并行仿真链路，不代表完整成功率。

**正式评测重新启动（18:55:53）**：新目录 `runs/libero_eval_full_20261206T105553Z`，远端 tmux `libero_eval_full_4gpu_v2`；启动检查为 `RUNNING`。四套每任务 50 次，共目标 2,000 episode，`RECORD_VIDEO=0`，检查点、统计文件、seed 与短检查一致。远端评测源码差异保存在 `patches/libero_eval_protocol.diff`，SHA-256 `e58ebaad4343c0e5c80cb5e83e3ccf5240882b9c36ced8588008ea64a55a5aa9`；后续须以新目录 `run_status.txt`、四套 `.status`、`summary.txt` 和总 episode 数判断完成。

冒烟使用 `NUM_TRIALS_PER_TASK=1`、`libero_spatial` 10 个任务、seed 7、replan 16、stride 4、EGL。正式评测按官方 40×50 协议启动，并关闭视频录制以保护共享盘空间。上述服务端/客户端与 EGL 启动器补丁只存在于远端工作副本；仓库的复现脚本对固定提交施加同样的评测接口改动，正式论文/报告应单独标注该协议修复。

## 2026-12-07：完整 LIBERO 闭环评测完成

四卡正式评测目录 `runs/libero_eval_full_20261206T105553Z` 于 12-06 18:55:53 至 12-07 01:49:53（UTC+8）运行。`run_status.txt` 为 `mode=full, exit_code=0`；四套 `.status` 均为 `0`，`summary.txt` 显示 `successful_suites: 4/4`、`worker_failures: 0`、`failed_suites: none`。原始汇总、四套逐 episode `episodes.jsonl`、每任务结果与服务端/客户端/runner 日志均已从远端复制到 [结果目录](../results/vjepa_policy_eval_20261206/)。

| 套件 | 成功 / episode | 成功率 |
|---|---:|---:|
| Spatial | 487 / 500 | 97.4% |
| Object | 500 / 500 | 100.0% |
| Goal | 483 / 500 | 96.6% |
| LIBERO-10 | 477 / 500 | 95.4% |
| **合计** | **1947 / 2000** | **97.35%** |

独立核验脚本从逐 episode JSONL 复算成功数，并检查四套各 10 个任务、每任务恰好 50 个不同 episode ID；与官方评测器汇总一致，见 [verification.json](../results/vjepa_policy_eval_20261206/verification.json)。按仓库预注册的干净 LIBERO 门槛（≥95.0%），**From Scratch 基线在本次协议下复现成功**。官方论文报告 97.25%，本次高 0.10 个百分点。比较时必须说明：训练由单卡 step 4000 检查点切换到四卡续训，AdamW 动量/数据位置未严格恢复；训练数据经本仓库流程转换且夹爪标签为 ±1；评测端为此修正了相机键、图像输入、任务键、夹爪映射和该容器的 EGL 设备选择。此结果仅覆盖干净 LIBERO，不代表 LIBERO-Plus 或抗环境扰动能力。

协作者重用模型的资产、哈希及代码口径见 [V-JEPA Policy 交付说明](VJEPA_POLICY_HANDOFF.md)。原实例已准备 40 个 T5 缓存文件的 `vjepa_policy_t5_cache.tar`（约 81MB，SHA-256 `382c5903b9477b77e076d497893a4f1b1dfebd4fb2fa1d1ff91bfe23cbbb52ad`）及 44 条逐文件哈希清单；最终权重约 2.3GB，视觉编码器约 5.15GB，二者仍在共享盘，未进入 Git。
