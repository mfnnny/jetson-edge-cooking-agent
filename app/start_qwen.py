import os
from pathlib import Path

server = Path(os.environ.get("LLAMA_SERVER", "/home/nvidia/llama.cpp/build/bin/llama-server"))
model = Path(os.environ.get("QWEN_GGUF", "/home/nvidia/models/qwen3.5-vl-4B/Qwen3.5-4B-Q4_K_M.gguf"))
mmproj = Path(os.environ.get("QWEN_MMPROJ", "/home/nvidia/models/qwen3.5-vl-4B/mmproj-F16.gguf"))

def main():
    if not server.is_file():
        raise SystemExit(f"找不到推理程序文件，{server}")
    if not os.access(server, os.X_OK):
        raise SystemExit(f"推理程序没有执行权限：{server}")
    if not model.is_file():
        raise SystemExit(f"找不到模型：{model}")
    if not mmproj.is_file():                                        # ← 新增
        raise SystemExit(f"找不到视觉投影文件：{mmproj}")           # ← 新增
    command = [
        str(server),
        "--model", str(model),
        "--mmproj", str(mmproj),                                    # ← 新增：开启多模态看图能力
        "--alias", "qwen-local",
        "--host", "127.0.0.1",
        "--port", "8080",
        "--ctx-size", "4096",
        "--parallel", "1",
        "--n-gpu-layers", "99",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--cache-ram", "0",   # 关闭服务端旧图片缓存囤积，彻底杜绝越跑越爆内存
        "--flash-attn", "on",
    ]
    print(f"模型：{model.name} + {mmproj.name}", flush=True)
    print("服务地址：http://127.0.0.1:8080", flush=True)
    os.execv(str(server), command)

if __name__ == "__main__":
    main()