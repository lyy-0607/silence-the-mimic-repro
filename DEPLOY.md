# 部署到华为云（ModelArts Notebook + 网页演示）

目标：把本项目的保护功能和网页演示跑在华为云上，拿到一个可以在浏览器里打开的地址。
下面是按实际验证环境整理的流程。控制台的按钮名称可能随版本略有变化，以实际页面为准。

## 0. 本地准备（约 1 分钟）

```bash
python scripts/download_models.py                              # 权重（约 106 MB）
python scripts/build_bank.py --device cpu                      # 参考库（默认用 data/vctk_16k，没有数据就用 sample_data/manifest.csv）
python scripts/make_deploy_bundle.py --with-sample-results     # 生成 dist/stm_deploy.zip（约 125 MB）
```

压缩包里已有代码、两套权重、样例数据和参考库，云上**不需要再联网下载任何模型**。

## 1. 领取算力券（代金券）

费用中心 → 优惠权益 → 代金券 → 领取 / 兑换。老师通过云班级发放的代金券通常直接出现在账号中，不需要激活码；如果拿到激活码，再在代金券页面兑换。
在"代金券"列表里能看到适用产品和有效期，Notebook 按需计费时会自动抵扣。
激活码不要写进任何提交的材料里。

## 2. 创建 Notebook

ModelArts 控制台 → Notebook → 创建，要点：

| 选项 | 建议 |
|---|---|
| 资源池 | 公共资源池 |
| 规格 | **2 核 8 GB CPU 可完成演示**：论文的方法对 4 秒语音约 11 秒；改进二和两处合在一起在 CPU 上很慢。要现场演示改进方法，优先选带 GPU 的规格 |
| 镜像 | 本次验证使用 **PyTorch 2.1.0-cuda12.1-py3.10.6-ubuntu22.04-x86_64**（自带 torch；CPU 规格也能用） |
| 存储 | 系统盘 50 GiB；可挂载 EVS 数据盘到 `/home/ma-user/work`（项目放在这里） |
| 自动停止 | 选一个够用的时长（例如 4 小时），避免忘记停止一直计费 |

说明：昇腾 NPU 规格暂不建议——需要额外安装 `torch_npu`，且 `torch.stft/istft` 在 NPU 上的支持没有验证。

## 3. 上传并启动（在 Notebook 的 JupyterLab 里）

1. 把 `dist/stm_deploy.zip` 上传到 Notebook。**如果 JupyterLab 因文件超过 100 MB 拒绝上传，先把压缩包拆成小于 100 MB 的分卷，再把分卷传到 OBS 或逐个上传到 JupyterLab。** 例如在本地拆成两个分卷：

   ```bash
   split -b 90M stm_deploy.zip stm_deploy.zip.part
   ```

   分卷上传到 Notebook 后，在 Terminal 里合并：

   ```bash
   cat stm_deploy.zip.part* > stm_deploy.zip
   ```

2. 打开 Terminal（File → New → Terminal），解压并安装依赖：

   ```bash
   mkdir -p /home/ma-user/work && cd /home/ma-user/work
   unzip -q stm_deploy.zip -d stm && cd stm
   python -m pip install -r requirements.txt -i https://repo.huaweicloud.com/repository/pypi/simple
   ```

   如果启动时出现 `ModuleNotFoundError: No module named '_cffi_backend'`，说明 `cffi` 没有装进当前 conda 环境，在同一个环境里强制重装即可：

   ```bash
   python -m pip install --force-reinstall cffi -i https://repo.huaweicloud.com/repository/pypi/simple
   ```

3. 用 ModelArts 端口代理启动网页（本次实际可用的方式）：

   ```bash
   cd /home/ma-user/work/stm
   export GRADIO_ROOT_PATH="https://authoring-modelarts.<当前区域>.huaweicloud.com/<Notebook 实例ID>/proxy/7860"
   python app.py --device cpu --port 7860
   ```

   把 `GRADIO_ROOT_PATH` 换成 Notebook 端口代理的完整地址，**末尾不要带 `/`**。例如区域为 `cn-southwest-2`、实例 ID 为 `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` 时，环境变量写：

   ```bash
   export GRADIO_ROOT_PATH="https://authoring-modelarts.cn-southwest-2.huaweicloud.com/xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx/proxy/7860"
   ```

   看到 `Running on local URL: http://0.0.0.0:7860` 后，在浏览器打开：

   ```text
   <GRADIO_ROOT_PATH>/
   ```

   **浏览器地址末尾的 `/` 必须保留**，否则 Gradio 6 的页面会白屏或没有样式。这个地址依赖运行中的 Notebook 实例，实例停止后需要重新启动服务才能访问。
   有 GPU 的规格把 `--device cpu` 换成 `--device cuda:0`。

- 不需要加 `--share`。本次实测 ModelArts 容器访问 gradio.live 的出口代理会返回 403，`--share` 无法生成公网链接；端口代理方式可以正常打开页面。
- 网页上方的"保护方法"下拉框有四种：论文的方法、改进一（录音有混响时更稳）、改进二（担心对方换用别的克隆模型时用）、两处合在一起（实验性），各自的结果见项目 README 的 2.10 节。CPU 规格上演示建议选前两种；命令行是 `python scripts/protect.py 录音.wav --variant eot|multi|both`。
- 部署包里的参考库是完整数据（104 位说话人）的，而注册语音只有样例数据的 12 位说话人。改进二和两处合在一起需要两个编码器的参考库是同一批说话人，这时程序会自动只用两边都有的 12 位（启动日志里有一行说明），所以这两种方法在云上的效果会比项目 README 里的全量结果弱，属正常现象。
- 部署包里没有带完整的 FreeVC 权重（1.7 GB），所以网页下半部分的"闭环对照"（用原始 / 受保护语音分别做克隆再判定）会自动隐藏，其余功能不受影响。
  想在云上演示闭环对照，先执行 `python scripts/download_models.py --only freevc-full`（需要能访问 Hugging Face 或 hf-mirror.com），再启动网页。

## 4. 验收与留证

- 浏览器打开地址 → 选一条示例语音或上传一段录音 → 选保护方法（默认是论文的方法）→ 点"开始保护" → 页面会给出受保护音频、频谱图、相似度、PESQ/STOI 和耗时；
  如果带了完整的 FreeVC 权重，页面下方还会给出两段克隆结果和"接受 / 拒绝"的判定。
- 截图留证：① Notebook 实例运行中的页面；② Terminal 里的启动输出（含端口代理地址）；③ 网页里的保护结果。

## 5. 用完停止

Notebook 列表里**停止**实例（停止后计算资源不再计费，磁盘仍会计费；彻底不用了就删除实例）。
