# ClearScan · 极清扫描

一款**极致简洁、丝滑、100% 离线、零广告**的原生 Android 文档扫描 App（Kotlin + Jetpack Compose + Material 3 + CameraX + OpenCV + ONNX Runtime），拍照后的扫描成片在去阴影、纸底纯白、字迹锐度与红章保色上超越普通平板扫描仪。

## 核心亮点

- **打开即拍，零干扰**：右下角一键拍照或相册多选导入，支持单页与连续多页速拍，CameraX 实时青绿文档追踪框平滑跟手不抖动。
- **离线 AI 精准切边 + 2.6× 圆形放大镜**：内置 DocAligner ONNX 自动精准定位复杂背景纸张四角；手动微调时自动浮现 2.6× 十字准星放大镜，手指绝不遮挡纸角。
- **离线 AI 书页曲面展平**：内置 UVDoc ONNX，一键拉平厚书装订弯折与褶皱纸张。
- **6 大超清扫描滤镜**：`超清扫描`、`合同红章`、`魔法色彩`、`极致黑白`、`省墨灰度`、`原图拉直`；支持单手长按瞬间对比原图、精细滑块调校与一键同步全组。
- **高清 PDF 一键分享**：原生导出 A4 标准留白 / A4 满幅 / 原比例 PDF，一键唤起系统分享（直达微信/QQ/钉钉/飞书/邮件）或直接存至 `Download/ClearScan`。

## 下载与发版

前往本仓库的 **Releases** 页面下载最新已签名 `ClearScan-v*.apk` 直接安装。

### 自动编译发版流程
1. 更新 `app/build.gradle.kts` 中的 `versionCode` / `versionName` 并在 `CHANGELOG.md` 补充对应版本段落。
2. 推送版本 Tag（如 `git tag v1.0.0 && git push origin v1.0.0`），GitHub Actions 将自动：
   - 下载并缓存离线 ONNX AI 模型打包进 APK
   - 运行单元测试并编译签名 Release APK
   - 自动生成 `SHA256SUMS.txt` 并发布 GitHub Release
