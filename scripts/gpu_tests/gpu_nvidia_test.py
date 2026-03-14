import torch
import subprocess

def get_gpu_info_nvidia_smi():
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,name,temperature.gpu,utilization.gpu,power.draw,clocks_event_reasons.gpu_idle', '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
        lines = result.stdout.strip().split('\n')
        gpus = []
        for line in lines:
            parts = [x.strip() for x in line.split(',')]
            if len(parts) >= 3:
                gpu_info = {
                    'index': parts[0],
                    'name': parts[1],
                    'temp': parts[2] + '°C',
                    'util': parts[3] + '%',
                    'power': parts[4] + 'W',
                    'throttled': parts[5] if len(parts) > 5 else 'N/A'
                }
                gpus.append(gpu_info)
        return gpus
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        if detail:
            print(f"nvidia-smi detailed query failed: {detail}")
        return None
    except FileNotFoundError:
        print("nvidia-smi not found in PATH.")
        return None

def main():
    print("="*60)
    print("GPU Information Script (using PyTorch + nvidia-smi)")
    print("="*60)

    # Is CUDA available?
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")

    if not cuda_available:
        print("No GPU detected via PyTorch. Make sure PyTorch is installed with CUDA support.")
        return

    # Number of GPUs and their properties
    device_count = torch.cuda.device_count()
    print(f"Number of GPUs: {device_count}\n")

    for i in range(device_count):
        print(f"--- GPU {i} ---")
        props = torch.cuda.get_device_properties(i)
        print(f"Name: {props.name}")
        print(f"Total Memory: {props.total_memory / 1e9:.2f} GB")
        print(f"Compute Capability: {props.major}.{props.minor}")
        print(f"Multiprocessors: {props.multi_processor_count}")
        print(f"CUDA Capability: {torch.cuda.get_device_capability(i)}")
        print(f"Current Memory Allocated: {torch.cuda.memory_allocated(i) / 1e6:.2f} MB")
        print(f"Current Memory Cached: {torch.cuda.memory_reserved(i) / 1e6:.2f} MB")

        # Try to get more detailed stats using nvidia-smi (temperature, utilization, power)
        gpu_stats = get_gpu_info_nvidia_smi()
        if gpu_stats and i < len(gpu_stats):
            stat = gpu_stats[i]
            print(f"Temperature: {stat['temp']}")
            print(f"Utilization: {stat['util']}")
            print(f"Power Draw: {stat['power']}")
            if stat['throttled'] and stat['throttled'] != 'N/A':
                print(f"Throttle Reasons: {stat['throttled']}")
        else:
            print("(nvidia-smi not available or no detailed stats)")

        print()

    # Performance test
    print("Running a quick matrix multiplication test...")
    a = torch.randn(5000, 5000, device='cuda')
    b = torch.randn(5000, 5000, device='cuda')
    torch.cuda.synchronize()
    import time
    start = time.time()
    c = torch.matmul(a, b)
    torch.cuda.synchronize()
    end = time.time()
    print(f"Time for 5000x5000 matmul: {end - start:.3f} seconds")

    print("\nAll done!")

if __name__ == "__main__":
    main()