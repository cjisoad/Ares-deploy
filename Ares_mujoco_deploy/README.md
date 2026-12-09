# Ares MuJoCo 仿真仓库

这里包含 Ares 和轮足版 Ares2w 的 MuJoCo Python 仿真与控制示例。

## Ares2w 闭链轮足仿真

源模型来自 `dog-petg-cad-inertials-mjcf.zip`。`../model/Ares2w/` 保留原始 `robot.xml`、STL 网格和导出元数据，`scene.xml` 在此基础上加入地面和电机。Python 仿真入口将轮关节设为连续转动，将轮地碰撞近似为半径 37 mm、宽 20 mm 的圆柱，保留原 STL 外观和每条腿的 `connect` 闭链约束。

在已安装 NumPy 和 MuJoCo 3.5 或更新版本的 Python 环境中运行如下命令。

```bash
cd /home/e980/Ares/Ares-deploy/Ares_mujoco_deploy
python3 examples/ares2w_traditional_control_demo.py
python3 examples/ares2w_traditional_control_demo.py --mode step --duration 8 --no-viewer
python3 examples/ares2w_traditional_control_demo.py --mode roll --vx 0.25 --yaw-rate 0.3
```

- `step` 是默认的对角踏步模式。程序复用 Ares 的步态相位、支撑腿和摆动腿逻辑，以轮心为足端做闭链逆运动学。12 个腿电机采用限幅 PD 控制，驱动髋关节、大腿关节和闭链曲柄 `chain1`。小腿关节和连杆末端关节由闭链约束带动。踏步时支撑轮跟随轮速命令，摆动轮的目标转速为零。零速度命令时用仿真里程计抑制机身纵向和偏航漂移。
- `roll` 保持腿部站姿，根据机身速度命令驱动轮子。`stand` 保持腿部站姿并将轮速目标设为零。
- `--vx` 和 `--vy` 分别表示机身向前和向左的速度，单位为 m/s。`--yaw-rate` 表示绕机身向上轴的逆时针角速度，单位为 rad/s。各轮使用其位置处的速度在可滚动方向上的投影，轮速限幅为 25 rad/s。固定轮当前站姿的横移能力接近零，转向时实际偏航速度也受轮地侧滑影响。

Python 接口如下。轮速和接触数组的顺序是 `FL, FR, RL, RR`。

```python
from sim.ares2w_simulation import Ares2wSimulation

sim = Ares2wSimulation()
sim.set_body_velocity(vx=0.25, vy=0.0, yaw_rate=0.0)
for _ in range(1000):
    sim.step("roll")
```

## 仓库结构

Ares 的运行链路是 `tools -> assets -> sim -> examples`。

- `tools/`：模型转换脚本目录。
  - `convert_ares_urdf_to_mjcf.py` 会把 Ares 的 URDF 和网格资源转换成 MuJoCo 可加载的 MJCF 文件。
  - 该脚本的输出写入 `assets/Ares.xml`。
- `assets/`：运行时模型资源目录。
  - 目前主要放置 `Ares.xml`，它是仿真器直接加载的 MJCF 模型文件。
- `sim/`：仿真核心目录。
  - `ares_mujoco_simulation.py` 定义 `AresMuJoCoSimulation`，负责加载模型、初始化姿态、执行步进、输出状态，并实现 MIT 风格的关节力矩控制接口。
- `robot_io/`：统一机器人底层 I/O 接口目录。
  - `types.py` 定义 `RobotBackend`、`MitJointCommand`、`RobotState`。
  - `sim_backend.py` 把 MuJoCo 仿真适配成统一 backend。
  - `rs02/` 独立放置 RS02 CANHub SocketCAN 协议、多路发送/接收线程、安全回零和 12 关节硬件 backend。
- `examples/`：示例目录。
  - `mit_control_demo.py` 演示如何直接调用 Python API 下发 MIT 控制指令并运行仿真。
  - `suspended_mit_demo.py` 演示机身固定在离地 1.5 米、四肢自然下垂并使用 MIT 力矩控制的场景。
  - `hanging_leg_control_demo.py` 演示机身固定在离地 1.5 米时，用 IK 驱动四条腿做最小摆动和支撑腿补偿，专门用于验证腿部逆解与分腿控制。
  - `free_fall_demo.py` 演示机身从离地 1 米自然下落至蓝色棋盘格地面的场景。
  - `state_machine_demo.py` 演示“初始状态 -> 站立 -> 位置控制/RL 控制”的上层状态机流程。
    可用 `m` 或 `damping` 进入阻尼保持模式，保持进入该模式瞬间的四肢关节角。
    进入位置控制或 RL 控制后可用 `WASD` 调速度，`Q/E` 调转向，`Space` 清零。
- `archive/`：归档参考目录。
  - 如果仓库中存在该目录，它只保留历史参考文件，不属于当前功能代码，不参与运行、导入或构建。

## 主要用法

### 生成 MJCF

```bash
cd /home/eden/Ares_deploy/Ares_mujoco_deploy
python3 tools/convert_ares_urdf_to_mjcf.py
```

### 运行仿真

```bash
cd /home/eden/Ares_deploy/Ares_mujoco_deploy
python3 sim/ares_mujoco_simulation.py
```

仿真默认从悬空站立姿态启动。可以通过参数调整底盘初始高度：

```bash
python3 sim/ares_mujoco_simulation.py --base-height 1.0
```

无界面运行：

```bash
python3 sim/ares_mujoco_simulation.py --no-viewer
```

### MIT 控制示例

```bash
cd /home/eden/Ares_deploy/Ares_mujoco_deploy
python3 examples/mit_control_demo.py
```

### 指定场景示例

```bash
python3 examples/suspended_mit_demo.py
python3 examples/hanging_leg_control_demo.py
python3 examples/free_fall_demo.py
```

### 状态机参数配置

状态机 demo 默认读取 `config/state_machine.yaml`。可以直接修改该文件里的站立/趴下时长、`kp/kd`、位置控制参数、RL policy、自动启动、日志参数，以及 MuJoCo viewer 右上角的关节力矩显示开关：

```bash
python3 examples/state_machine_demo.py
```

终端命令：`s` 站立，`m` 或 `damping` 阻尼保持，`p` 位置控制，`r` RL 控制，`c` 趴下，`reset` 重置仿真，`quit` 退出。`p/r` 状态下可用 `w/x/a/d/q/e/space` 调整速度命令。倒地后输入 `reset` 会恢复初始趴下姿态、清零速度和控制命令，并重新创建状态机。

阻尼保持模式使用中低 `damping_kp` 和较高 `damping_kd` 保持进入模式瞬间的 12 关节角。拖动 MuJoCo 中的机器人不会更新保持目标；释放后仍会回到进入阻尼模式时的四肢关节姿态。该模式保持的是四肢相对机身的关节姿态，不会无条件把 floating base 固定在空间中。如果进入阻尼保持后仍然塌下去，优先调高 `damping_kp`，再适当调高 `damping_kd`。

`state_machine_demo.py` 进入 MuJoCo 时使用 `CROUCH_POSE` 作为初始关节姿态，默认从 `drop_height: 1.0` 高度自由下落。`CROUCH_POSE` 的关节顺序是 `lf_hip, lf_thigh, lf_calf, rf_hip, rf_thigh, rf_calf, lb_hip, lb_thigh, lb_calf, rb_hip, rb_thigh, rb_calf`：

```python
CROUCH_POSE = [
    0.1000,
    -1.6031,
    0.8000,
    -0.0165,
    1.5592,
    -0.8100,
    -0.0616,
    -1.3158,
    -0.1600,
    0.2322,
    1.7753,
    -0.4100,
]
```

也可以指定其他配置文件，命令行参数会覆盖 YAML 中的同名参数：

```bash
python3 examples/state_machine_demo.py --config config/state_machine.yaml --kp 60 --kd 3
```

关节力矩显示也可以用命令行临时控制：

```bash
python3 examples/state_machine_demo.py --show-torque-overlay
python3 examples/state_machine_demo.py --no-show-torque-overlay
```

检查 YAML 是否生效，可以打印最终运行配置：

```bash
python3 examples/state_machine_demo.py --print-config --no-viewer
python3 examples/state_machine_demo.py --print-config --no-viewer --kp 60
```

RL 控制默认加载：

```text
/home/eden/Ares_deploy/archive/rl_training/logs/rsl_rl/ares_flat/2026-06-12_17-23-30/exported/policy.onnx
```

进入 RL 控制需要安装 Python 包 `onnxruntime`，普通站立和位置控制不依赖该包。

自动站立后进入 RL：

```bash
python3 examples/state_machine_demo.py --auto-stand --auto-rl
```

### RS02 底层接口

RS02 真机底层控制不混入 `control/` 或 `sim/`，统一放在 `robot_io/rs02/`。当前真机链路使用 RobStride USB_CANHUB 的原生 Linux SocketCAN 接口：`can_lf/can_rf/can_lr/can_rr`。旧的 CH340 AT 串口封装已弃用。

默认配置文件是 `config/rs02_hardware.yaml`，其中集中保存 CANHub 接口、电机 ID、`sign`、零点、软限位、回零参数和 RL/IMU 门禁。默认所有真实电机都是 `enabled: false`，需要按真机 ID、方向、零位和限位确认后再逐个打开。

电机物理零点按 `state.motor_zero_pose: crouch` 处理，即回零后电机角 `0 rad` 对应 Ares URDF/MJCF 的 `CROUCH_POSE`。backend 使用：

```text
motor_angle = sign * (urdf_joint_angle - CROUCH_POSE[j]) + zero_offset
urdf_joint_angle = sign * (motor_angle - zero_offset) + CROUCH_POSE[j]
```

底层 backend dry-run 检查：

```bash
python3 examples/rs02_backend_demo.py --duration 2
python3 examples/rs02_backend_demo.py --print-config
```

状态机切换到 RS02 backend 的 dry-run 检查：

```bash
python3 examples/rs02_state_machine_dry_run.py --duration 3 --auto-stand
```

真实 RS02 输出只在底层 backend demo 中开放，并且必须显式确认：

```bash
python3 examples/rs02_backend_demo.py --live --i-understand-live-rs02
```

真机状态机入口会先执行全电机安全回零，成功后才进入 Ares 状态机：

```bash
python3 examples/rs02_state_machine_live.py --live --i-understand-live-rs02
```

在未确认 12 个电机的 ID、`sign`、`zero_offset`、软件限位和急停手段前，不要打开 `enabled: true`，也不要运行 live 状态机。

#### RS02 真机安全边界

真机相关默认安全边界如下：

- `config/rs02_hardware.yaml` 中 12 个关节默认都是 `enabled: false`。
- `rs02_backend_demo.py` 默认 dry-run，只有同时传入 `--live --i-understand-live-rs02` 才允许连接真实 RS02 总线。
- `rs02_state_machine_live.py` 必须同时传入 `--live --i-understand-live-rs02`，并且会在状态机启动前先执行全电机安全回零。
- 回零成功后，backend 将电机 `0 rad` 映射为 `CROUCH_POSE`，状态机看到的初始关节状态是趴窝姿态。
- RS02 live backend 有 `command_timeout`，上层长时间不更新命令时会切到低 `kd` 阻尼命令。
- 退出、异常或 `Ctrl+C` 时会调用 `stop()`，发送零 MIT 命令并 disable 已使能电机。
- `kp/kd/torque/angle/speed` 会先经过 RS02 协议范围限幅，目标角度还会经过每个关节配置的软限位。
- 未收到新鲜反馈时，backend 不会把旧反馈当成有效闭环状态更新。
- live RL 默认禁止。只有 `config/rs02_hardware.yaml` 中配置 `rl.allow_live: true` 且提供 `rl.imu_source` 后，真机入口才允许进入 RL。

#### 上实机前必须完成的工作

这套算法上真实机器狗前，建议按下面顺序推进，不能跳过前面的硬件确认直接跑状态机或 RL：

1. 硬件断电检查：确认急停、外部断电手段、电机独立供电、CANH/CANL/GND、终端电阻、线束固定和机械限位。
2. 单电机通信检查：只使能一个电机，确认 `motor_id`、反馈角度、速度、力矩、温度和错误码能稳定读取。
3. 方向和零位标定：逐个关节确认 `sign` 和 `zero_offset`，保证 `joint_pos` 增减方向和仿真 `JOINT_ORDER` 一致。
4. 软件限位确认：为每个关节填写保守的 `joint_min/joint_max` 或 `motor_min/motor_max`，先用小范围动作验证限位不会越界。
5. 阻尼模式测试：低 `kp` 配合小 `kd`，逐个电机确认停止、异常退出和 `Ctrl+C` 后能安全 disable。
6. 单电机小角度测试：低 `kp/kd`、低幅度目标角，从一个电机开始验证角度控制，不加载整机。
7. 单腿三电机测试：只打开一条腿，验证 hip/thigh/calf 的映射、限位、反馈和急停。
8. 12 电机只读反馈：全部电机接上但不主动输出大刚度，确认 12 路反馈稳定、无 ID 冲突、无 stale feedback。
9. 12 电机低阻尼测试：全部电机 `kp=0`、小 `kd`，验证 stop/watchdog/disable。
10. 低增益站立前检查：把仿真的站立目标转换到真实电机角度后，人工确认每个目标都在机械安全范围内。
11. 低增益静态姿态测试：只做慢速 ramp 到静态目标，不运行步态、不运行位置控制、不运行 RL。
12. 位置控制实机测试：先低速度、低步幅、低 `kp/kd`，记录 `joint_tau`、反馈延迟、饱和比例和温度。
13. RL 上实机前：必须先通过同一 backend 的 dry-run、仿真回放、动作限幅、动作斜率限制、观测 sanity check 和 emergency stop 测试。

实机测试期间建议始终保留日志：时间戳、12 关节目标角、反馈角、速度、反馈力矩、`kp/kd/tau_ff`、错误码、温度、命令延迟和反馈更新时间。

核心接口：

```python
sim.set_mit_command(kp, q_des, kd, dq_des, tau_ff)
state = sim.step()
```

控制律为：

```text
tau = kp * (q_des - q) + kd * (dq_des - dq) + tau_ff
```
