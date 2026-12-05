[English](README.md) | **中文**

[![GPLv3 License](https://img.shields.io/badge/License-GPL%20v3-yellow.svg)](https://opensource.org/licenses/)

:star: **2026 更新：** 性能与外观全面升级的新版本已发布：https://github.com/divertingPan/video_scanner/releases

📷 如果你对制作实体硬件线阵扫描相机感兴趣，可以查看：https://github.com/divertingPan/Line_Scan_Camera

# video_scanner

从视频中生成线阵扫描图像

![sample](img/1612934113750.png)

<img src="img/1612974206140.png" title="" alt="output preview" width="640">

![output preview](img/1612974211721.png)

![output preview](img/1612974217162.png)

源码运行方式：在 Python 环境中安装 `requirements.txt` 中的依赖包，然后运行 `main.py`

发行版软件使用方式：直接运行可执行文件 `scan_ver_0.4.1`

（Mac 和 Ubuntu 版本尚未经过完整测试。如果遇到任何 Bug，欢迎提交 Issue。）

## v0.4.1：

修复了若干问题：

现在在处理视频时，预览窗口下方以及自适应速度检测图表中的时间指示器能够正确显示。

更新了视频解码器的选择方式。

具体内容请参阅更新日志（[change log](https://github.com/divertingPan/video_scanner/releases)）。

⚠️ 如果无法打开Ubuntu版本的软件，请查看终端输出，若显示：

```shell
qt.qpa.plugin: From 6.5.0, xcb-cursor0 or libxcb-cursor0 is needed to load the Qt xcb platform plugin.
qt.qpa.plugin: Could not load the Qt platform plugin "xcb" in "" even though it was found.
This application failed to start because no Qt platform plugin could be initialized. Reinstalling the application may fix this problem.

Available platform plugins are: wayland-brcm, wayland-egl, wayland, minimal, linuxfb, vkkhrdisplay, minimalegl, eglfs, vnc, xcb, offscreen.
```

请尝试：

```shell
sudo apt-get update
sudo apt-get install libxcb-cursor0
```

## v0.4.0：

[**AI 内容声明**：本版本使用了 AI 编程工具对软件进行了重构（特别是界面升级与性能优化部分）。]

现在处理速度与自动画面稳定器均比旧版本更快，并且可以选择可用的硬件解码器。

新版本的操作面板更加清晰易用。

![v040 操作面板](img/v040_param.png)

主界面如下图所示，将鼠标悬停在各功能元素上即可查看对应的说明提示。

首次启动时将自动跟随你的系统语言和主题设置。你也可以手动切换深色/浅色主题，以及中文/英文界面语言。

![v040 浅色主题与英文界面](img/v040_light_en.png)
![v040 深色主题与中文界面](img/v040_dark_cn.png)

## [以下为历史版本记录]

用于查阅和归档历史更新记录。

## v0.3.5：

1. 修复了自适应灵敏度（adaptive sensitivity）设为 1 时检测失败的 Bug。
2. 新增视频画面稳定器，用于平滑手持拍摄视频的抖动。

![stabilizer](img/fig_stable.jpg)

该算法以第一帧作为“锚点（anchor）”帧并检测关键点，后续帧均会对齐到第一帧检测到的关键点上。

注意：为使视频稳定器达到最佳效果，运动物体的前景和背景不宜过于“干净”（需要提供足够的关键点用于匹配），且在视频拍摄过程中不宜发生过大变化。如需在左侧画布中预览稳定效果，请在加载视频前勾选“video stabilizer”选项；若已加载视频，请勾选该选项后重新加载视频。此外，如需在启用稳定器的情况下计算运动信息，请在点击“calculate move”前先勾选该选项。

已知问题：启用稳定器会显著降低图像生成速度。

## v0.3.4：

优化了已加载视频的预览性能，现在拖动进度条时的响应速度更快。

## v0.3.3：

![main UI](img/ver_0.3.3.png)

1. 现在可以编辑运动检测结果。先点击“calculate move”按钮获取运动信息，再点击“process”进行处理；你也可以在文本框中直接修改运动信息。（位置帧的第一个数字始终为 `0`，表示检测位置的起始帧。）

如需更好地理解分段（splitting）参数，请参考以下示例。

![parameters](img/parameters.png)

2. 新增“stop”按钮，用于中断处理进程。

3. 更新了 `save_img` 函数，现在以 100% 质量保存 JPEG 文件。

## v0.3：

1. 默认保存目录改为导入视频所在的根目录。

2. 使用 `cv2.imencode()` 替代 `cv2.imwrite()`，以支持包含特殊字符（如中文）的保存路径。

3. 在“adaptive”自适应模式下新增分段宽度提示，方便检查运动检测结果。

## v0.2：

新增自适应运动检测功能。

博客文章：https://divertingpan.github.io/post/moving_detection/

## v0.1：

博客文章：https://divertingpan.github.io/post/train_scanning/

## 硬件方案

详见项目仓库：https://github.com/divertingPan/Line_Scan_Camera
