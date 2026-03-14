import time

import torch
import torch_directml
import torch.nn as nn
import torch.optim as optim

# force default dtype to float16 due to DirectML (max: float32)
torch.set_default_dtype(torch.float16)
dtype = torch.float16

print("Searching for the DirectML device...")
try:
    dml = torch_directml.device()
    print(f"✅ GPU device found: {dml}")
except Exception as e:
    print(f"❌ Error: {e}")
    raise SystemExit(1)


print("\n=== Creating and testing tensors ===")
tensor_cpu = torch.tensor([1.0, 2.0, 3.0], dtype=dtype)
print(f"Tensor on CPU created: shape={tensor_cpu.shape}, dtype={tensor_cpu.dtype}")
tensor_gpu = tensor_cpu.to(dml)
print(f"Tensor moved to GPU: device={tensor_gpu.device}, dtype={tensor_gpu.dtype}")
print(f"GPU tensor values: {tensor_gpu.cpu().numpy()}")

print("\n=== Testing operations ===")
a = torch.randn(3, dtype=dtype).to(dml)
b = torch.randn(3, dtype=dtype).to(dml)
c = a + b
d = torch.matmul(a, b)
print(f"a + b shape: {c.shape}, device: {c.device}")
print(f"a·b dot product: {d.cpu().item():.3f}")

print("\n=== System info ===")
print(f"PyTorch version: {torch.__version__}")
print(f"Default dtype: {torch.get_default_dtype()}")

print("\n=== Performance test (matrix multiplication) ===")
size = 1024
x = torch.randn(size, size, dtype=dtype).to(dml)
y = torch.randn(size, size, dtype=dtype).to(dml)
# GPU version
start = time.time()
z = torch.matmul(x, y)
_ = z.cpu().numpy()[0, 0]
gpu_time = time.time() - start
# CPU version
x_cpu = x.cpu()
y_cpu = y.cpu()
start = time.time()
z_cpu = torch.matmul(x_cpu, y_cpu)
cpu_time = time.time() - start
print(f"GPU time: {gpu_time:.4f}s")
print(f"CPU time: {cpu_time:.4f}s")
if gpu_time > 0.001:  # Avoid division by zero
    print(f"Speedup: {cpu_time/gpu_time:.1f}x")

print("\n=== Performance test (Training loop) ===")

class SimpleClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(10, 512)
        self.layer2 = nn.Linear(512, 2048)
        self.layer3 = nn.Linear(2048, 512)
        self.layer4 = nn.Linear(512, 2)
    def forward(self, x):
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))

def training_linear(device):
    model = SimpleClassifier().to(device)  # Move the model to the GPU

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    inputs = torch.randn(16, 10, dtype=dtype).to(device)  # Move data to GPU
    labels = torch.randint(0, 2, (16,)).to(device)

    print(f"Training on {device}...")
    start = time.time()
    model.train()
    for epoch in range(5):
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()  # Backprop runs on the Intel GPU
        optimizer.step()
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

    return time.time() - start

device = dml
gpu_training_time = training_linear(device)
print(f"GPU training time: {gpu_training_time:.4f}s")
device = "cpu"
cpu_training_time = training_linear(device)
print(f"CPU training time: {cpu_training_time:.4f}s")
if gpu_training_time > 0.001:  # Avoid division by zero
    print(f"Speedup: {cpu_training_time/gpu_training_time:.1f}x")


print("\n" + "="*50)
print("= GPU Intel DirectML Test Completed =")
print("=     GPU is working correctly!     =")
print("="*50)