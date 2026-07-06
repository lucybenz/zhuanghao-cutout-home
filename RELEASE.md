# 发布说明

## GitHub 仓库

GitHub 仓库只包含源码、网页界面、启动脚本、测试和文档。

不包含：

- `.venv-cuda12/`
- `runtime/`
- `dist/`
- `data/history/`
- `models/*.onnx`
- 绿色整合包 zip

## 绿色包

绿色整合包建议通过网盘或 GitHub Release 外链发布：

```text
ZhuanghaoAI-Cutout-Home-YYYYMMDD-HHMMSS.zip
```

发布时建议同时提供 SHA256 校验码。

## 推荐发布文案

装好抠图 家用版是一个本地离线抠图工具，面向家庭用户、学生和个人创作者。图片只在本机处理，不上传云端，不需要账号，也不包含联网 API Key。

本项目代码采用 MIT 协议开源。第三方模型版权归原作者所有，使用者应自行遵守模型原始许可证。
