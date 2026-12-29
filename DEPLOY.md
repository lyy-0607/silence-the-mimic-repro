# 部署到华为云（ModelArts Notebook + 网页演示）

目标：把本项目的保护功能和网页演示跑在华为云上，拿到一个可以在浏览器里打开的地址。
下面是完整流程。控制台的按钮名称可能随版本略有变化，以实际页面为准。

## 0. 本地准备（约 1 分钟）

```bash
python scripts/download_models.py                              # 权重（约 106 MB）
python scripts/build_bank.py --device cpu                      # 参考库（默认用 data/vctk_16k，没有数据就用 sample_data/manifest.csv）
python scripts/make_deploy_bundle.py --with-sample-results     # 生成 dist/stm_deploy.zip（约 125 MB）
```

压缩包里已有代码、两套权重、样例数据和参考库，云上**不需要再联网下载任何模型**。

## 1. 激活算力券（代金券）

费用中心 → 优惠权益 → 代金券 → 激活/兑换，输入老师给的激活码。
激活后在"代金券"列表里能看到它，以及适用产品和有效期。Notebook 按需计费时会自动抵扣。
激活码不要写进任何提交的材料里。

## 2. 创建 Notebook

ModelArts 控制台 → Notebook → 创建，要点：

| 选项 | 建议 |
|---|---|
| 资源池 | 公共资源池 |
| 规格 | **CPU（如 4 核 8 GB）即可演示**：论文的方法、改进一每条语音几秒到十几秒；改进二和两处合在一起在 CPU 上很慢（每条约 54 秒和 109 秒），要演示这两种请选 GPU（T4 等），显卡上四种方法每条 2–9 秒 |
| 镜像 | 公共镜像里选 **PyTorch 2.x + CUDA**（自带 torch） |
| 存储 | 系统盘不小于 **10 GB**（装依赖 + 解压要占几个 GB） |
| 自动停止 | 选一个够用的时长（例如 4 小时），避免忘记停止一直计费 |

说明：昇腾 NPU 规格暂不建议——需要额外安装 `torch_npu`，且 `torch.stft/istft` 在 NPU 上的支持没有验证。

## 3. 上传并启动（在 Notebook 的 JupyterLab 里）

1. 把 `dist/stm_deploy.zip` 拖进左侧文件列表（上传到 `/home/ma-user/`）。
2. 打开 Terminal（File → New → Terminal），执行：

```bash
unzip -q stm_deploy.zip -d stm && cd stm
pip install -r requirements.txt -i https://repo.myhuaweicloud.com/repository/pypi/simple
python app.py --device cpu --port 7860 --share
```

- 有 GPU 的规格把 `--device cpu` 换成 `--device cuda:0`。
- 网页上方的"保护方法"下拉框有四种：论文的方法、改进一（录音有混响时更稳）、改进二（担心对方换用别的克隆模型时用）、两处合在一起（实验性），各自的结果见项目 README 的 2.10 节。CPU 规格上演示建议选前两种：改进二和合在一起每条语音要 54 秒和 109 秒上下（本机 CPU 上测的，云上的 CPU 可能更慢）。命令行是 `python scripts/protect.py 录音.wav --variant eot|multi|both`。
- 部署包里的参考库是完整数据（104 位说话人）的，而注册语音只有样例数据的 12 位说话人。改进二和两处合在一起需要两个编码器的参考库是同一批说话人，这时程序会自动只用两边都有的 12 位（启动日志里有一行说明），所以这两种方法在云上的效果会比项目 README 里的全量结果弱，属正常现象。
- `--share` 会让 Gradio 打印一行 `Running on public URL: https://xxxx.gradio.live`，这就是可以发给别人的演示地址。
- 如果云上访问不到 gradio.live（`--share` 报网络错误），去掉 `--share`，改用 Notebook 自带的端口代理：
  在浏览器打开 `https://<当前 Notebook 页面的域名>/modelarts/public/proxy-7860/`（需要已登录控制台，适合自己演示或屏幕共享）。
- 部署包里没有带完整的 FreeVC 权重（1.7 GB），所以网页下半部分的"闭环对照"（用原始 / 受保护语音分别做克隆再判定）会自动隐藏，其余功能不受影响。
  想在云上演示闭环对照，先执行 `python scripts/download_models.py --only freevc-full`（需要能访问 Hugging Face 或 hf-mirror.com），再启动网页。

## 4. 验收与留证

- 浏览器打开地址 → 选一条示例语音或上传一段录音 → 选保护方法（默认是论文的方法）→ 点"开始保护" → 页面会给出受保护音频、频谱图、相似度、PESQ/STOI 和耗时；
  如果带了完整的 FreeVC 权重，页面下方还会给出两段克隆结果和"接受 / 拒绝"的判定。
- 截图留证：① Notebook 实例运行中的页面；② Terminal 里的启动输出（含公网地址）；③ 网页里的保护结果。

## 5. 用完停止

Notebook 列表里**停止**实例（停止后计算资源不再计费，磁盘仍会计费；彻底不用了就删除实例）。
