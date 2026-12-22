import torch

# 설치된 PyTorch 버전을 확인해요.
print("PyTorch 버전:", torch.__version__)

# PyTorch 빌드가 CUDA를 지원하는지 확인해요.
print("PyTorch CUDA 빌드:", torch.version.cuda)

# CUDA GPU를 사용할 수 있는지 확인해요.
print("CUDA 사용 가능:", torch.cuda.is_available())

if torch.cuda.is_available():
    # 첫 번째 GPU의 이름을 확인해요.
    print("GPU 이름:", torch.cuda.get_device_name(0))

    # GPU 개수를 확인해요.
    print("GPU 개수:", torch.cuda.device_count())

    # 실제 텐서를 GPU에서 생성해 연산해요.
    x = torch.randn(1000, 1000, device="cuda")
    y = torch.matmul(x, x)

    print("텐서 장치:", y.device)
    print("연산 결과 크기:", y.shape)
else:
    print("CUDA를 사용할 수 없어 CPU 환경으로 실행해요.")