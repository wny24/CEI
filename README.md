# CEI 复现说明（xHand ↔ G2）

本目录独立复现论文 **[CEI: A Unified Interface for Cross-Embodiment Visuomotor Policy Learning in 3D Space](https://arxiv.org/abs/2601.09163)**（IEEE RA-L / arXiv:2601.09163）的 **Stage I 跨末端对齐**，并将原论文 Stage II 的 **DP3（点云）策略**替换为 **[LeRobot ACT](https://huggingface.co/docs/lerobot/en/act)**（本体感觉 → 动作 chunk），**不修改仓库内 `CEI/` 以外的任何文件**。

目标 embodiment：本目录内 `CEI/assets/robots/xarm7_xhand`（源）与 `CEI/assets/robots/xarm7_g2_gripper`（目标）。URDF 及依赖 mesh（含 `xarm7/`、`xhand/`）已内置，拆出 `CEI/` 后仍可独立加载。

---

## 0. 关于你现有数据格式的确认（重要）

路径：`data/real/motherboard-placement/episode_*.npz`

当前每条 episode 包含：

| 字段 | 形状 / 含义 |
|------|-------------|
| `qpos` / `action` | `(T, 38)`：左右各 19 DoF（xArm7 7 + xHand 12） |
| `left_*` / `right_*` | 单侧 19 维 |
| `rgb_video_file` + `*.mp4` | RGB 视频 |
| **点云 / depth** | **不存在** |

论文 CEI 的观测是：

$$
o_t=(o_t^{\mathrm{pcd}},\,o_t^{\mathrm{arm}},\,o_t^{\mathrm{ee}})
$$

其中 $o_t^{\mathrm{pcd}}$ 来自 RealSense 等 RGB-D。本仓库**策略训练已改为 ACT**，只使用对齐后的关节 `qpos` / `action`，**不依赖点云**。

两阶段分工：

1. **对齐（trajectory alignment）**：源关节 + URDF 功能点 → 目标关节轨迹；**不需要点云**。
2. **策略（ACT）**：读取阶段 1 写出的 `cei_*.npz` 中的 `qpos`、`action`，用 LeRobot 的 `ACTPolicy` 做 imitation learning。

对齐 pipeline 仍可能写出 `pointcloud`（含 fallback 桌面点云），仅作可选调试；**ACT 训练会忽略该字段**。

---

## 1. 目录结构

```
CEI/
  assets/robots/                # 自包含 URDF + mesh（可独立于 monorepo）
    xarm7/                      # 臂 mesh（xHand URDF 相对引用）
    xhand/                      # 手 mesh
    xarm7_xhand/                # xHand 左右 URDF
    xarm7_g2_gripper/           # G2 URDF + mesh
  cei/
    math/dcd.py                 # Directional Chamfer Distance (Eq.1)
    kinematics/embodiment.py    # 可微 FK + 功能表示 X={(p,n)}
    kinematics/mesh_sampler.py  # 指尖/夹爪 mesh 采样 + FPS
    alignment/trajectory_align.py  # 逐帧序列优化 (Eq.2)
    synthesis/observation.py    # 动作 a_t=q_{t+1} +（可选）点云合成
    data/real_npz.py           # motherboard NPZ 读取
    act/                        # LeRobot ACT：NPZ dataset / policy / train
    pipeline.py                 # 端到端对齐转换
  configs/
    train_act.yaml
    xhand_to_g2.yaml
  scripts/
    smoke_test.py
    run_alignment.py
    train_act.py
    npz_to_lerobot.py           # 可选：NPZ → LeRobotDataset
  requirements.txt
  outputs/
```

依赖安装（建议用仓库已有 venv）：

```bash
cd /path/to/crosseef-merged
uv pip install --python .venv/bin/python -r CEI/requirements.txt
```

---

## 2. 数学与数据逻辑

### 2.1 功能表示（Functional Representation）

对每个 embodiment，从接触相关 mesh（xHand 五指 tip；G2 左右 finger）均匀采样点，并取面法向：

$$
X=\{(p_i,n_i)\}_{i=1}^{N}
$$

经可微 FK（`pytorch_kinematics`）变换到世界系。

- **xHand（单侧）**：可控关节 19（7 臂 + 12 手），功能点约 $5\times 24$。
- **G2**：可控关节 8（7 臂 + `drive_joint`）；URDF 中其余夹爪关节为 mimic，FK 时复制 `drive_joint`。功能点约 $2\times 48$。

### 2.2 Directional Chamfer Distance（Eq.1）

$$
\begin{aligned}
\mathrm{DCD}(X,X')
&= \frac{1}{N}\sum_i\min_j\big(\lVert p_i-p'_j\rVert_2-\lambda\langle n_i,n'_j\rangle\big) \\
&+ \frac{1}{N'}\sum_j\min_i\big(\lVert p'_j-p_i\rVert_2-\lambda\langle n'_j,n_i\rangle\big)
\end{aligned}
$$

默认 $\lambda=0.5$（论文 V-A）。功能相似度定义为 $-\mathrm{DCD}$。

### 2.3 轨迹对齐（Eq.2）

对源轨迹 $\{q_t\}$ 算 $X_t=\mathrm{FK}_E(q_t)$。对每一帧把目标关节 $q'_t$ 当可学习变量：

$$
\min_{q'_t}\;\mathcal{L}_{\mathrm{align}}
= w_1\,\mathrm{DCD}(X_t,X'_t)+w_2\,\mathcal{L}_{\mathrm{limit}}(q'_t)
$$

默认 $w_1=w_2=1$，Adam，最多 300 step，连续 10 步无改进则 early stop。  
**序列暖启动**：$q'^{(0)}_{t+1}\leftarrow\hat q_t$，保证时序平滑。

### 2.4 动作与观测（供 ACT）

对齐后每个时刻：

- **状态 / 本体感觉**：$o_t=\hat q_t$（目标 embodiment 关节）
- **动作**：$a_t=\hat q_{t+1}$（末帧重复）

ACT（Zhao et al. / LeRobot）在训练时预测长度为 $chunk\_size$ 的动作序列，loss 为 L1 +（可选）VAE KL。

无相机时，LeRobot ACT 要求提供 `observation.environment_state`；本实现将同一 `qpos` 同时写入 `observation.state` 与 `observation.environment_state`。

阶段 1 输出 NPZ（ACT 实际读取加粗字段）：

```text
# --side right/left
qpos:         (T, 8)        # 单臂 G2  ← ACT observation
action:       (T, 8)        # = qpos[t+1]
source_qpos:  (T, 19)
# --side both
qpos:         (T, 16)       # [left_g2, right_g2]  ← ACT observation
action:       (T, 16)
left_qpos / right_qpos: (T, 8)
source_qpos:  (T, 38)       # 源双臂 xHand
align_losses:(T,)
pointcloud:   (T, 1024, 3)  # 可选；ACT 不使用
```

---

## 3. 运行指令

### 3.1 冒烟测试（FK / DCD / 对齐 / ACT 前向）

```bash
cd /path/to/crosseef-merged
.venv/bin/python CEI/scripts/smoke_test.py
```

期望末尾打印 `SMOKE OK`。

### 3.2 xHand → G2 数据转换（对齐 pipeline）

`--side` 决定转换范围：

| `--side` | 行为 | 输出 `qpos` / `action` |
|----------|------|------------------------|
| `right` / `left` | 只对齐该侧 | `(T, 8)` 单臂 G2 |
| `both` | **同一条 episode 内**左右各对齐一次，再拼成一份双臂 demo | `(T, 16)` = 左 8 + 右 8 |

分开跑两次（右目录 + 左目录）**不会**自动合成双臂文件；要双臂请用 `--side both`。

**关键参数含义：**

| 参数 | 含义 |
|------|------|
| `--stride` | 时间下采样步长。对源轨迹取 `qpos[::stride]`；`1`=每帧都对齐，`5`=每隔 4 帧取 1 帧（更快、更短） |
| `--max-frames` | 下采样后最多保留多少帧参与对齐；`0`=不截断（用完整子采样序列），`>0`=只取前 N 帧 |
| `--max-steps` | **每一帧** Adam 优化的最大迭代步数（论文约 300）；越大通常对齐越好、越慢；连续无改进会 early stop。`both` 时左右各跑一遍，总耗时约 ×2 |
| `--max-episodes` | 处理输入目录中前多少条 `episode_*.npz`；`0`=全部，`1`=只跑第一条（调试用） |

快速验证（右手，子采样帧）：

```bash
.venv/bin/python CEI/scripts/run_alignment.py \
  --input-dir data/real/motherboard-placement \
  --output-dir CEI/outputs/xhand_to_g2 \
  --side right \
  --source xhand_right \
  --target g2 \
  --stride 5 \
  --max-frames 80 \
  --max-steps 100 \
  --max-episodes 0 \
  --device cpu
```

更接近论文对齐设置（仅右手）：

```bash
.venv/bin/python CEI/scripts/run_alignment.py \
  --input-dir data/real/motherboard-placement \
  --output-dir CEI/outputs/xhand_to_g2_full_right \
  --side right \
  --source xhand_right \
  --target g2 \
  --stride 1 \
  --max-frames 0 \
  --max-steps 300 \
  --max-episodes 0 \
  --device cuda
```

仅左手：

```bash
.venv/bin/python CEI/scripts/run_alignment.py \
  --input-dir data/real/motherboard-placement \
  --output-dir CEI/outputs/xhand_to_g2_full_left \
  --side left \
  --source xhand_left \
  --target g2 \
  --stride 1 \
  --max-frames 0 \
  --max-steps 300 \
  --max-episodes 0 \
  --device cuda
```

**左右手同时转换（推荐，得到双臂 G2 一条数据）：**

```bash
.venv/bin/python CEI/scripts/run_alignment.py \
  --input-dir data/real/motherboard-placement \
  --output-dir CEI/outputs/xhand_to_g2_full_bimanual \
  --side both \
  --target g2 \
  --stride 1 \
  --max-frames 0 \
  --max-steps 300 \
  --max-episodes 0 \
  --device cuda
```

`both` 产物字段示例：

```text
qpos:         (T, 16)   # [left_g2(8), right_g2(8)]  ← ACT 直接用
action:       (T, 16)
left_qpos:    (T, 8)
right_qpos:   (T, 8)
source_qpos:  (T, 38)   # 源双臂 xHand
align_losses / align_losses_left / align_losses_right
```

产物：`CEI/outputs/.../cei_episode_*.npz` + `manifest.json`。

### 3.3 ACT 训练（推荐：直接读 NPZ）

默认超参见 `configs/train_act.yaml`（chunk 100、AdamW $1\times10^{-5}$、KL weight 10）。

```bash
.venv/bin/python CEI/scripts/train_act.py \
  --data-dir CEI/outputs/xhand_to_g2 \
  --output-dir CEI/outputs/act_g2 \
  --epochs 2000 \
  --batch-size 8 \
  --chunk-size 100 \
  --device cuda
```

短跑验证：

```bash
.venv/bin/python CEI/scripts/train_act.py \
  --data-dir CEI/outputs/xhand_to_g2_smoke \
  --output-dir CEI/outputs/act_smoke \
  --epochs 3 --batch-size 2 --warmup-steps 2 \
  --chunk-size 16 --dim-model 128 --dim-feedforward 256 \
  --n-encoder-layers 2 --n-heads 4 \
  --num-workers 0 --device cpu
```

产物：

- `last.pt` / `epoch_XXXX.pt`：含 `state_dict` + `stats.json` 归一化统计
- `pretrained_last/`：LeRobot `save_pretrained` 格式（便于后续工具链）

### 3.4（可选）导出 LeRobotDataset + 官方 CLI 训练

若希望走 Hugging Face `lerobot-train`：

```bash
.venv/bin/python CEI/scripts/npz_to_lerobot.py \
  --data-dir CEI/outputs/xhand_to_g2 \
  --output-dir CEI/outputs/lerobot_cei_g2 \
  --repo-id local/cei_g2

lerobot-train \
  --dataset.repo_id=local/cei_g2 \
  --dataset.root=CEI/outputs/lerobot_cei_g2 \
  --policy.type=act \
  --output_dir=CEI/outputs/act_lerobot_cli \
  --policy.device=cuda \
  --wandb.enable=false \
  --policy.push_to_hub=false
```

---

## 4. 与论文 / LeRobot 的对应关系

| 组件 | 本目录实现 |
|------|------------|
| Functional representation | mesh 面采样 + face normals |
| `pytorch_kinematics` FK | `cei.kinematics.embodiment` |
| DCD Eq.1 | `cei.math.dcd` |
| 序列对齐 Eq.2 | `cei.alignment.trajectory_align` |
| 动作合成 $a_t=\hat q_{t+1}$ | `cei.synthesis.observation` |
| **策略（原论文 DP3 / V-B）** | **改为 LeRobot `ACTPolicy`（`cei.act`），state-only** |

未覆盖：空间增广（VII-A）、EIS 多模态初始化（VII-B）、真机 closed-loop 部署、相机图像条件 ACT。

---

## 5. 推荐工作流

1. `smoke_test.py` → 确认 URDF / FK / ACT 前向。
2. `run_alignment.py` 转换若干 episode，检查 `mean_align_loss` 与 `qpos` 限位。
3. `train_act.py --data-dir <对齐输出>` 训练；用 loss（L1 / KLD）判断可学性。
4. （可选）`npz_to_lerobot.py` + `lerobot-train`。
5. （可选）真机用对齐后的 `action` 或 ACT 输出做开环/闭环回放。

---

## 6. 引用

```
Wu et al., "CEI: A Unified Interface for Cross-Embodiment Visuomotor Policy
Learning in 3D Space", arXiv:2601.09163, 2026.
Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost
Hardware", RSS 2023.  (ACT)
LeRobot: https://github.com/huggingface/lerobot
```
