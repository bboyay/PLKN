import torch
print(torch.cuda.is_available())  # 返回True表示有可用CUDA
print(torch.version.cuda)  # 显示CUDA版本号