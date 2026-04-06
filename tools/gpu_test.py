import torch
print(torch.cuda.is_available())        # True = 有 GPU 且可用                                 
print(torch.cuda.get_device_name(0))    # 顯示 GPU 型號，例如 NVIDIA GeForce RTX 3080
print(torch.cuda.memory_allocated())    # 目前已分配的 GPU 記憶體 (bytes)