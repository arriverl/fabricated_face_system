# 捏造人脸系统

文字描述生成人脸图像。后续支持脸型、眉、眼、鼻、嘴局部微调。

## 文献基础

以 [TediGAN](https://arxiv.org/abs/2012.03308)（CVPR 2021）为参考，使用 **Stable Diffusion 1.5** 复现文本引导人脸生成，适配 8GB 显存。

详见 [`docs/01_文献调研与复现方案.md`](docs/01_文献调研与复现方案.md)。

## 使用步骤

```bash
cd fabricated_face_system
pip install -r requirements.txt

# 1. 下载模型（首次，约 4GB 核心权重，已下载可跳过）
python scripts/download_model.py

# 2. 冒烟测试
python scripts/smoke_test.py

# 3. 命令行生成
python cli.py "戴眼镜的温和微笑女性，职业照风格" --seed 42

# 4. 启动 Web 界面
python app.py
```

浏览器打开 http://127.0.0.1:7860

## 项目结构

```
fabricated_face_system/
├── app.py                  # Web 界面
├── cli.py                  # 命令行
├── config.yaml             # 配置
├── scripts/
│   ├── download_model.py   # 模型下载
│   └── smoke_test.py       # 快速测试
├── src/
│   ├── generator.py        # 生成核心
│   ├── prompt_builder.py   # Prompt 构建
│   └── attribute_editor.py # Phase 2 微调（预留）
├── models/                 # 本地模型（不提交 git）
└── outputs/                # 生成结果
```

## 路线图

- [x] Phase 1：文字 → 人脸生成
- [ ] Phase 2：局部微调（脸型 / 眉 / 眼 / 鼻 / 嘴）
