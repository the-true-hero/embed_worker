# truehero Embed

该目录提供独立的 GPU worker，webapp 通过自己的 `webapp.app.feature_client.FeatureClient` 直接提交 Redis 任务。图片由 worker 从 S3 兼容存储读取，任务通过 Redis Streams 分发。

| 文件 | 职责 | 启动方式 |
| --- | --- | --- |
| `embed/worker.py` | 消费任务、下载并校验图片、合并并发请求、调用推理模块 | Compose 的 `embed-worker` 服务运行 `python -m embed.worker` |
| `embed/inference.py` | 加载 TorchScript、图片预处理、批量模型计算 | 由 worker 导入 |
| `embed/config.py` | 环境配置、预处理版本标识 | 由上述模块导入 |

## Redis 推理协议

一次请求的调用顺序为：webapp → Redis Stream → GPU worker → 推理模块 → Redis 结果和完成事件。没有 embed HTTP API。共享协议位于 [utils 的推理协议](../utils/truehero/features.py)，提交方和 worker 都会校验请求。模型标识、预处理策略和维度由 worker 随 Redis 心跳发布，webapp 只接受存活且配置一致的 GPU worker。

默认的 `features` 队列接收 `embedding_batch` 任务。请求包含预期 `model_id` 和 1–128 个图片项，每项提供 SHA256 ID 和 `originals/` 或 `queries/` 下的 S3 键。worker 下载图片前会校验模型标识，按请求顺序返回 512 维向量。特征结果和完成事件保留一小时。

worker 通过自己的 `truehero.storage.S3Client` 实例读取图片，并在任务排空后关闭连接池。worker 使用有界解码池、预取和 CUDA streams 重叠执行。

## GPU 部署

GPU worker 由 Docker Compose 常驻管理，配置 `restart: unless-stopped`。先安装 NVIDIA Container Toolkit，在 `.env` 中通过 `EMBED_GPU_DEVICE` 选择 GPU。在同级 `webapp` 仓库运行 `bash start_services.sh` 后，`docker compose ps embed-worker` 可查看状态，`docker compose logs -f embed-worker` 可查看日志。模型推理不在宿主机 Python 中运行。


## 预处理策略

通过 `.env` 中的 `TRUEHERO_PREPROCESSING` 选择 `small_288`（默认）、`square_288` 或 `square_320`。worker 将策略写入 Redis 元数据，webapp 的 `/api/metrics` 会返回该策略；策略也会参与 `model_id`。默认策略保留现有标识，已有图库无需变更。

修改后运行 `bash start_services.sh`，或重建/重启 `embed-worker` 和 `webapp`。切换策略后需要重新为图库生成对应版本的向量；旧向量保留其原模型标识，不会被新策略复用。

任务运行时由 `TaskProducer`（Redis 连接及结果客户端）与 `TaskConsumer`（执行、续租和恢复）组成。worker 显式调用消费者的 `start()`，退出时先排空消费者，再关闭 Redis 和 S3 连接。

## 独立构建

将 SSCD 的 `sscd_disc_mixup.torchscript.pt` 放在本仓库的 `embed/` 下，将 `utils` 仓库放在同级目录，然后在仓库根目录运行 `docker build --build-context utils-src=../utils -t truehero-embed:1.0 .`。独立运行镜像时，需接入与 webapp 相同的 Redis 和 S3，设置相同的 `REDIS_KEY_PREFIX` 和 `FEATURE_QUEUE_NAME`，并将 NVIDIA GPU 暴露给容器。

## 测试

从本仓库根目录运行以下命令。测试使用模拟推理，验证 worker 的任务校验、心跳、关闭行为和预处理配置。

```sh
python -m pip install -e ../utils
python -m unittest discover -s tests -v
```
