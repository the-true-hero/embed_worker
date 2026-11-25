# truehero Embed

为 truehero 提供图片特征提取服务。

使用 [sscd-copy-detection](https://github.com/facebookresearch/sscd-copy-detection) 模型提取图片特征向量，默认使用[sscd_disc_mixup](https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt)

准备有 `small_288`、`square_288` 和 `square_320` 三种图片预处理方式，默认为 `small_288` 保留图片长宽比信息。

从 Redis 读取任务，应该配合 webapp 使用。

如果要在容器部署且使用 GPU 推理，你应该参考 [安装 NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)。

纯 CPU 推理设置 `DEVICE=cpu`，并用普通容器启动。

> SSCD 的负载较低，尽可能提高图片预处理过程有助于提升吞吐量，充分利用 GPU 资源。你可以通过设置 `PREPROCESS_WORKERS` 环境变量来增加图片预处理的并发数。

你还需要为 embed_worker 配置 Redis 连接信息，以及 S3 的访问信息。
