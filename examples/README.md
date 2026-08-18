# self_vllm 示例代码

本目录包含可直接运行的示例代码，配合教程使用效果更佳。

## 示例列表

| 文件 | 说明 | 对应教程 |
|------|------|---------|
| [01_basic_inference.py](01_basic_inference.py) | 最基础的推理流程：分词 → 编码 → 推理 → 解码 | Tutorial 01, 02 |
| [02_paged_attention_demo.py](02_paged_attention_demo.py) | PagedAttention 可视化演示，展示内存块分配过程 | Tutorial 04 |
| [03_batch_scheduling_demo.py](03_batch_scheduling_demo.py) | Continuous Batching 调度可视化 | Tutorial 05 |
| [04_server_demo.py](04_server_demo.py) | 启动 API 服务并发送请求 | Tutorial 07 |

## 运行方式

```bash
# 确保已安装项目
pip install -e .

# 运行示例
python examples/01_basic_inference.py
```

## 注意事项

- 所有示例都设计为可以在 CPU 上运行（无需 GPU）
- 示例使用小型 mock 数据，不需要下载大模型
- 每个示例都包含详细的中文注释
