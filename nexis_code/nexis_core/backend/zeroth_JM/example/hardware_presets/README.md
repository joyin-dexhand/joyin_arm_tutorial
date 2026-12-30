# 硬件配置预设（选用）

## 三层分别是什么？

```
devices        ← 物理适配器怎么连电脑（COM 口 / USB 设备）
    ↓
can_channels   ← 这一路 CAN 总线走哪个适配器、第几通道
    ↓
motors         ← 总线上有哪些电机（motor_id + 单位 profile）
```

**`devices` 里的每一项** = 一块硬件（串口桥、zeroth USB2CAN、周立功等）。  
**`can_channels` 里的 `"device": "dev0"`** = 这路 CAN 挂在上面哪块硬件上（引用 `devices` 的键名，不是 COM 口号）。

| 你用的硬件 | `backend` | 在 `devices` 里写什么 |
|------------|-----------|------------------------|
| 泥人等虚拟串口 | `serial` | `"port": "COM17"`, `"baud": 921600` |
| zeroth USB2CAN | `usb2can` | `"device_index": 0`（第几块 USB 设备） |
| 周立功 | `controlcanfd` | `"device_index": 0` |

**没有 COM 口，是因为当前配置选了 `usb2can`，走 USB 而不是串口。**  
若用泥人科技等串口桥，请用 `single_serial.json` 或把 `devices` 改成 `backend: serial` 并填写 `port` / `baud`。

### 串口示例

```json
"devices": {
  "com17_bridge": {
    "backend": "serial",
    "port": "COM17",
    "baud": 921600
  }
},
"can_channels": {
  "ch0": { "device": "com17_bridge" }
}
```

### USB2CAN 示例（当前 hardware_config.json 同类）

```json
"devices": {
  "zeroth_0": {
    "backend": "usb2can",
    "device_index": 0
  }
},
"can_channels": {
  "ch0": { "device": "zeroth_0" }
}
```

## 文件一览

| 文件 | 场景 |
|------|------|
| `single_serial.json` | 单通道单电机：虚拟串口（改 `port`） |
| `single_zeroth_usb2can.json` | 单通道单电机：zeroth USB2CAN |
| `single_controlcanfd.json` | 单通道单电机：周立功 ControlCANFD |
| `single_ch_multi_motors.json` | **单通道多电机**，各用 `J1/J2/J3_unit_profile` |
| `multi_2x_zeroth_2ch.json` | 2 块 zeroth × 每块 2 通道 = 4 路 |

## 单通道多电机（常见场景）

一路 CAN 上挂多个电机，每个电机在 `motors` 里单独配置 `motor_id` 和 `profile`。
`profile` 对应 `signal_mapping_config.json` 中的 `J1_unit_profile` / `J2_unit_profile` / `J3_unit_profile`（力矩换算系数不同）。

```json
{
  "can_channels": { "ch0": { "device": "dev0" } },
  "motors": {
    "J1": { "can_channel": "ch0", "motor_id": 1, "profile": "J1_unit_profile" },
    "J2": { "can_channel": "ch0", "motor_id": 2, "profile": "J2_unit_profile" },
    "J3": { "can_channel": "ch0", "motor_id": 3, "profile": "J3_unit_profile" }
  }
}
```

```python
from hardware import use_preset, open_motors_on_channel

use_preset("single_ch_multi_motors")

with open_motors_on_channel("ch0") as (bus, motors):
    j1, j2, j3 = motors["J1"], motors["J2"], motors["J3"]
    j1.set_current(0.5)   # 按 J1 的 Nm 系数换算
    j2.set_current(1.0)   # 按 J2 的 Nm 系数换算
```

只操作其中一个电机时仍可用 `open_motor("J2")`，会单独打开总线。

## 用法

```python
from hardware import open_motor, open_motors_on_channel, use_preset, MultiChannelHub

use_preset("single_zeroth_usb2can")
with open_motor("J1") as (bus, motor):
    motor.set_profile_position(0.5, 10.0, 5.0)

use_preset("multi_2x_zeroth_2ch")
hub = MultiChannelHub()
hub.open_all_enabled()
```

把 `example/hardware_config.json` 换成任意预设内容，也可作为全局默认。
