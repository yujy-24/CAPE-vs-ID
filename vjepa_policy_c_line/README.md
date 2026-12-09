# C 线代码：ID / CAPE 辅助目标接入 V-JEPA Policy（2026-12-09）

设计预注册：`docs/C线_VJEPA接入设计.md`；过程与冒烟结果：`docs/IDvsCAPE_实验记录.md` §29。
工作副本在 `E:\world_model\vjepa_policy\c_line\`（本目录为其快照，改动请在工作副本改后重新同步）。

## 文件

- `aux_heads.py` — IDHead（反演头：相邻时间片隐变量→4 步动作块，L2）与 CAPEHead
  （动作查询交叉注意解码 + g_φ 投影；三分支 {u1,u2,u_T} 逐对 InfoNCE，τ=0.07，
  负例=批内他行+时间邻 T3+换动作分支）。几何常量以运行时掩码为准：
  224px、每片 392 token、n_ctx=392、n_tgt=1568、10 帧。
- `aux_policy.py` — `AuxVJEPAPolicy(VJEPAPolicy)`：官方 forward 逐行复刻 + 第三损失项
  `+ λ·L_aux`（梯度经 prediction 进预测器共享主干）；`AUX_INIT_CKPT` 全量续载
  checkpoint（键审计：missing 仅限 aux_head.*）。
- `c_train_entry.py` — 4090 三臂入口：类替换注入（`vp.VJEPAPolicy = AuxVJEPAPolicy`
  后调用官方 `train_vjepa_policy.main()` 原文，保住 packed-state 契约的同一性检查）。
  环境变量 `AUX_ARM={none,id,cape}`、`AUX_LAM`、`AUX_INIT_CKPT` 选臂。
- `smoke_aux_heads.py` / `gpu_smoke_c_line.py` — CPU/GPU 冒烟（均已通过；GPU 版需
  checkpoint + T5 缓存路径，见脚本头）。

## 远端 4×4090 启动（先同步本仓库最新提交）

`run_remote.sh` 使用 `/root/shared-nvme/vjepa_policy/` 下已有的固定官方代码、
四套 LeRobot 数据、最终基线检查点、T5 缓存与 quantile stats。脚本通过官方
`TRAIN_SCRIPT` 入口替换训练脚本；`AUX_INIT_CKPT` 加载 predictor、action expert、
proprio encoder 权重后从新优化步 0 开始，不使用官方 `--resume`。ID/CAPE 的
`aux_head` 注册在 predictor 内，所以进入官方优化器及 predictor 检查点；
对照组不带头。三臂均为全局批 128、seed 7、每卡 B8、累积 4、目标 6000 步。

```bash
BASE=/root/shared-nvme/vjepa_policy
cd "$BASE/CAPE-vs-ID"
git pull --ff-only
bash -n vjepa_policy_c_line/run_remote.sh
```

1. **两步真实冒烟**：对照、ID、CAPE 三臂依次跑 `smoke`，核对各自
   `status.txt` 为 `exit_code=0`，并确认 `aux_head_check.txt` 报
   `AUX_HEAD_CHECK_OK`。脚本先检查 ID/CAPE checkpoint 的 predictor
   state 含 `aux_head.*`，随后删除仅供冒烟的检查点，保留日志以节省共享盘。
2. **真实数据标定**：`calibrate id`、`calibrate cape` 各跑 50 步。
   实际传给官方入口 `--lr 0`，因此参数不更新；每个优化步记录一次 rank0
   `loss_aux`。标定检查点检查后删除，保留日志。用 `calibration_summary.py` 要求两组各 50 个值且正常退出，
   计算 `λ_CAPE=0.05×mean(L_ID)/mean(L_CAPE)`，将值及日志入实验记录。
3. **6k 步试点**：先 `train none 0`，再 `train id 0.05`，最后
   `train cape <标定 λ>`；每臂一个新输出目录。`SAVE_EVERY=0` 只在结束
   保存最终检查点，避免 150GB 共享盘中间检查点挤满空间。Trainer 的
   `loss` 指标记录含加权辅助项的总损失，rank0 每 10 个优化步另记
   `[aux-train] loss_aux=...` 以便监测；两臂总损失绝对值不能直接比较。
4. **评测前导出**：ID/CAPE 的原始 predictor checkpoint 带辅助头，
   用 `export_policy_checkpoint.py` 删除 `aux_head.*` 键后另存，供固定
   V-JEPA Policy serving 加载；对照组无需导出。导出需额外约 2.3GB/臂。

远端完整命令及状态检查见下方。启动新的长运行前，必须确认当前没有其他训练进程，
并保留至少一个完整最终 checkpoint 的磁盘余量。

```bash
BASE=/root/shared-nvme/vjepa_policy
CLINE="$BASE/CAPE-vs-ID/vjepa_policy_c_line"
tmux new-session -d -s c_smoke_none "bash '$CLINE/run_remote.sh' smoke none 0"
# 结束后检查：
R=$(cat "$BASE/runs/latest_c_line_smoke_none.txt")
cat "$R/status.txt"
tail -n 20 "$R/launcher.log"
```

后续同理依次运行 `smoke id 0.05`、`smoke cape 0.05`；三臂都通过后才
执行 `calibrate id`、`calibrate cape`，再执行三次 `train`。每次使用不同
tmux 会话名并等待前一次 `exit_code=0`。GPU 冒烟和标定日志要保存；
对于未验证的参数、失败或中断要如实记录。官方 release 本体不修改。
