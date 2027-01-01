# snake_robot

用 Python 和 MuJoCo 研究蛇形机器人的管道运动与地面步态。SnakePipe 包含论文的 36 关节数值模型，以及面向 40 关节机器人的控制器和场景检查。C_Pedal 包含地面步态与曲线跟踪实验。

## 从独立验证开始

在仓库根目录打开 PowerShell。基础验证只需前三项依赖，无需外部机器人文件。本地验证环境为 Windows、Python 3.9、MuJoCo 3.2.7。

```powershell
python -m pip install numpy==2.0.2 scipy==1.13.1 mujoco==3.2.7
python SnakePipe/verify.py
```

看到 `PASS: quadrature, geometry, slip balance and finite trajectories` 表示数值检查通过。查看 `SnakePipe/results/summary.json` 可了解关节峰值和跟踪误差。该检查不判定 40 关节机器人是否通过管道。

## 40 关节仿真

先阅读 [外部模型与许可范围](THIRD_PARTY.md)。将环境变量指向有使用权限的 MJCF 目录，保留 XML 引用的相对路径。管道实验使用 Snake_Robot_o40_pipe6.xml 和 Snake_Robot_o40_pipe194.xml，地面实验使用 Snake_Robot_o40.xml。asset 子目录应有 c_head.stl、c_link_H.stl、c_link_V.stl、c_tail.stl 和 Pipe-100mm-3T_low.stl 等模型引用的网格。

```powershell
python -m pip install -r requirements.txt
$env:SNAKE_ROBOT_MODEL_DIR = 'C:\path\to\mujoco_model'
python SnakePipe/run.py --case straight --headless
```

下表按 [Inazawa 等人的图 10](https://doi.org/10.3389/frobt.2021.629368) 列出仿真命令。保留 40 关节模型与舵机参数，调整步态与控制。结果来自历史仿真，采用本项目的验收条件，不能据此认定与论文实机等效。

| 场景 | 从仓库根目录运行 | 参考记录 |
| --- | --- | --- |
| A · 90° 分岔 | `python SnakePipe/run.py --case junction --headless` | h2 通过，126.90 s 离开分岔 |
| B · 管道错位 | `python SnakePipe/run.py --case shear --gap 100 --headless` | p2 通过，另有 50、75 mm 预设 |
| C · 局部堵塞 | `python SnakePipe/run_block.py --solve --headless` | a1 通过 |
| D · 变径 | `python SnakePipe/run_diameter.py --solve --headless` | m9 通过 |
| E · 管内向管外 | `python SnakePipe/run_inout.py --preset E8 --solve --headless` | E6、E8 均因接触过深中止，未通过 |
| F · 管外缠绕 | `python SnakePipe/run_inout.py --preset Q2 --solve --headless` | Q2 在 79.02 s 完成转移，约 2.93 圈 |

[参考记录](SnakePipe/presets) 中的 metrics.json 含控制参数和运行指标，audit.json 含验收结果。新运行写入 results，优先读取本地同名参数。仓库不含完整轨迹，C 至 F 首次运行须加 `--solve`，可追加 `--video` 导出视频。部分命令即使关闭交互窗口仍需 OpenGL 渲染环境。地面步态可用 `python C_Pedal/run_cpedal40.py` 打开查看器。

## 贡献

提交前请按 [检查清单](.github/pull_request_template.md) 写明复现步骤、数据来源和已知差距。原创部分采用 [MIT 许可证](LICENSE)。
