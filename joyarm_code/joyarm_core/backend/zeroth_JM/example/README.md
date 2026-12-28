# CAN FD Motor Control Demo

简化版 CAN FD 协议 demo，架构与 `core/` 一致：**CAN 协议** 与 **USB/硬件传输** 分离。

## 硬件配置（选用预设）

最简配置在 [`hardware_presets/`](hardware_presets/)：

| 预设 | 场景 |
|------|------|
| `single_serial` | 单通道串口桥（泥人等，改 `port`） |
| `single_zeroth_usb2can` | 单通道单电机 zeroth USB2CAN |
| `single_ch_multi_motors` | 单通道多电机，各用 J1/J2/J3_unit_profile |
| `multi_2x_zeroth_2ch` | 2×zeroth，每卡 2 通道 |

```python
from hardware import use_preset, open_motor, open_motors_on_channel, MultiChannelHub

# 一路 CAN 上多个电机，profile 各不相同
use_preset("single_ch_multi_motors")
with open_motors_on_channel("ch0") as (bus, motors):
    motors["J1"].set_current(0.5)
    motors["J2"].set_current(1.0)

use_preset("single_zeroth_usb2can")
with open_motor("J1") as (bus, motor):
    motor.set_profile_position(0.5, 10.0, 5.0)

use_preset("multi_2x_zeroth_2ch")
hub = MultiChannelHub()
hub.open_all_enabled()
```

结构只有三层：`devices`（连什么）→ `can_channels`（哪路 CAN）→ `motors`（电机 ID + `profile`）。
`profile` 引用 `signal_mapping_config.json` 里的单位换算。详见 `hardware_presets/README.md`。

`hardware_config.json` 为全局默认（当前等同 `single_ch_multi_motors`），可整份替换为任一预设。

当前 `example/` 下运行模式 demo 统一使用“一发一收”反馈：模式选择帧第 4 byte（`feedback_period_ms`）固定为 `0`。

## 架构

```
┌─────────────────────────────────────────────────────────┐
│  demo_*.py                                              │
│    hardware_config.json → open_motor / open_bus         │
│    ZerothBus / ZerothMotor (SI API)                     │
│    ZerthCanFdProtocol / CanTransport                    │
└─────────────────────────────────────────────────────────┘
```

- **协议层** `build_*` / `parse_feedback` 只处理 CAN **raw** 整数
- **传输层** `CanTransport` 通过 `TransportConfig` + `HardwareBackend` 切换硬件
- **单位层** `J1_unit_profile`：10mA→Nm、RPM→rad/s、cnt→rad（`signal_mapping_config.json`）

## 文件结构

```
example/
├── bootstrap.py                - 路径引导 + 常用符号导出
├── hardware_config.json        - 全局默认硬件配置（可换成任一预设）
├── hardware_presets/           - 单通道 / 多通道最简配置（供选用）
├── hardware.py                 - 配置加载、use_preset / open_bus / open_motor
├── signal_mapping_config.json  - 单位 profile 配置
├── can_transport.py            - 转发 core.transport
├── zeroth_canfd_protocol.py    - 协议编解码入口
├── demo_common.py              - 单位换算、EEPROM/RAM 读写辅助
├── build_zeroth_jm_zip.py      - 打包 zeroth_JM.zip
├── gen_spec.py                 - 协议规范 HTML 生成器
├── protocol_spec.yaml / .html  - 协议规范文档
│
├── demo_current_mode.py        - 电流模式（力矩 Nm）
├── demo_profile_velocity.py    - 轮廓速度（rad/s）
├── demo_profile_position.py    - 轮廓位置（rad）
├── demo_usb2can_profile_position.py
├── demo_mit_mode.py            - MIT 模式
├── demo_protection_params.py   - 保护参数 (EEPROM)
├── demo_offline_params.py      - 离线参数 (EEPROM)
├── demo_online_params.py       - 在线参数 (RAM)
├── demo_ota_upgrade.py         - OTA 固件升级
├── demo_zero_set.py            - 一键标零
│
└── README.md
```

解压 **zeroth_JM.zip** 后可独立运行（已内置 JSON 与协议依赖模块），无需 `core/` 目录。

## 使用

```bash
pip install -r requirements.txt

# 运动模式 demo（可选第3参数指定适配器，默认 serial_bridge）
python demo_current_mode.py COM3
python demo_current_mode.py COM3 1 serial_bridge

python demo_profile_velocity.py COM3
python demo_profile_position.py COM3
python demo_mit_mode.py COM3

# 参数读写
python demo_protection_params.py COM3
python demo_offline_params.py COM3
python demo_online_params.py COM3

# OTA / 标零
python demo_ota_upgrade.py --com COM9 --bin firmware.bin --motors 0 1
python demo_zero_set.py COM13 1
```

## API 快速参考

高层 SDK（推荐，`ZerothMotor`）：

```python
from hardware import use_preset, open_motor

use_preset("single_zeroth_usb2can")
with open_motor("J1") as (bus, motor):
    motor.enable(...)
    motor.set_profile_position(0.5, 10.0, 5.0)

    # 阻塞：等待本电机最新周期反馈（超时返回 None）
    st = motor.wait_state(timeout_s=0.3)

    # 非阻塞：取缓存里最近一次解析结果（可能为 None）
    cached = motor.get_latest_state()

    # 多电机共享总线：先抽干再读缓存
    bus.poll_feedback(timeout_s=0.01)
    cached = motor.get_latest_state()
```

底层传输（协议 raw）：

```python
from example.can_transport import CanTransport
from example.zeroth_canfd_protocol import ZerothCanFdProtocol as P, RunningMode
from example.demo_common import setup_unit_profile, format_feedback_line

transport = CanTransport("COM3", adapter="serial_bridge", motor_id=1)
transport.connect()
uc = setup_unit_profile("J1_unit_profile")  # Nm / rad/s / rad

# 下发：物理量 → to_raw → build（协议 raw）
raw_t = uc.to_raw("current", 1.0)
transport.send_protocol(P.build_current_cmd(1, target_current=raw_t))

# 接收：parse_feedback 得 raw → to_physical 显示
fb = transport.read_feedback()
print(format_feedback_line(fb, uc))

transport.close()
```

## 对比 core

| 模块 | core | example |
|------|------|---------|
| 协议类名 | `ZerthCanFdProtocol` | `ZerothCanFdProtocol`（别名） |
| 硬件适配器 | `zerth_can_adapter.py` | 复用 core，经 `CanTransport` |
| Chirp/Stream60 | 支持 | 不包含 |
| 单位 profile 默认 | `protocol_raw` | demo 默认 `J1_unit_profile` |
