"""
训练监控后端 API
提供 GPU 状态、训练日志、进程信息的 JSON API
用法: python monitor_server.py [port]
"""

import http.server
import json
import subprocess
import re
import os
import sys
import socketserver
import threading
import time

# ============ 配置区域（根据你的项目修改）============
LOG_FILE = r"D:\code\Dinomaly\saved_results\vitill_realiad_sep_test_3cls\log.txt"
VISUALIZE_DIR = r"D:\code\Dinomaly\visualize\vitill_realiad_sep_test_3cls"
SAVED_RESULTS_DIR = r"D:\code\Dinomaly\saved_results\vitill_realiad_sep_test_3cls"
CATEGORIES = ["audiojack", "transistor1", "vcpill"]
TOTAL_ITERS = 500
# =====================================================

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765


def get_gpu_info():
    """获取 GPU 信息"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            parts = result.stdout.strip().split(", ")
            if len(parts) >= 9:
                return {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "gpu_util": int(parts[2]),
                    "mem_util": int(parts[3]),
                    "mem_used": int(parts[4]),
                    "mem_total": int(parts[5]),
                    "temperature": int(parts[6]),
                    "power_draw": float(parts[7]),
                    "power_limit": float(parts[8]),
                }
    except Exception as e:
        print(f"GPU info error: {e}")
    return None


def get_training_log():
    """读取训练日志并解析进度"""
    log_data = {
        "raw_lines": [],
        "current_category": None,
        "current_iter": 0,
        "current_loss": None,
        "results": [],
        "total_progress": 0,
        "status": "idle",  # idle, training, evaluating, visualizing, done
        "log_file_exists": os.path.exists(LOG_FILE),
    }

    if not os.path.exists(LOG_FILE):
        return log_data

    try:
        with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except:
        return log_data

    log_data["raw_lines"] = lines[-30:]  # 保留最近30行

    completed_cats = 0
    current_cat = None
    current_iter = 0
    current_loss = None
    status = "idle"

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # 检测当前类别
        for cat in CATEGORIES:
            if f"Training {cat}" in line or line.startswith(cat + ":") or f"[{cat}]" in line:
                current_cat = cat
                break

        # 检测迭代进度
        iter_match = re.search(r'iter\s*\[(\d+)/(\d+)\].*loss:([\d.]+)', line)
        if iter_match:
            current_iter = int(iter_match.group(1))
            current_loss = float(iter_match.group(3))
            status = "training"

        # 检测评估结果
        result_match = re.search(
            r'(\w+):\s*I-Auroc:([\d.]+),\s*I-AP:([\d.]+),\s*I-F1:([\d.]+),\s*P-AUROC:([\d.]+),\s*P-AP:([\d.]+),\s*P-F1:([\d.]+),\s*P-AUPRO:([\d.]+)',
            line
        )
        if result_match:
            cat = result_match.group(1)
            if cat in CATEGORIES:
                log_data["results"].append({
                    "category": cat,
                    "i_auroc": float(result_match.group(2)),
                    "i_ap": float(result_match.group(3)),
                    "i_f1": float(result_match.group(4)),
                    "p_auroc": float(result_match.group(5)),
                    "p_ap": float(result_match.group(6)),
                    "p_f1": float(result_match.group(7)),
                    "p_aupro": float(result_match.group(8)),
                })
                completed_cats += 1
                current_iter = TOTAL_ITERS  # 已完成
                current_cat = cat

        # 检测可视化状态
        if "Saving visualization" in line or "Saving vis" in line:
            status = "visualizing"
        elif "Visualization saved" in line or "vis saved" in line:
            status = "done"

        # 检测开始训练
        if "Start training" in line or "Training" in line and current_iter == 0:
            if status != "visualizing":
                status = "training"

    # 检测是否已全部完成
    for line in lines[-5:]:
        if "Mean:" in line:
            status = "done"
            break

    log_data["current_category"] = current_cat
    log_data["current_iter"] = current_iter
    log_data["current_loss"] = current_loss
    log_data["status"] = status

    # 计算总进度
    if len(CATEGORIES) > 0:
        log_data["total_progress"] = round(
            (completed_cats * TOTAL_ITERS + current_iter) / (len(CATEGORIES) * TOTAL_ITERS) * 100, 1
        )

    return log_data


def get_visualize_info():
    """获取可视化结果信息"""
    info = {"exists": False, "categories": {}}
    if not os.path.exists(VISUALIZE_DIR):
        return info

    info["exists"] = True
    try:
        for cat in os.listdir(VISUALIZE_DIR):
            cat_path = os.path.join(VISUALIZE_DIR, cat)
            if os.path.isdir(cat_path):
                files = os.listdir(cat_path)
                img_count = len([f for f in files if f.endswith('.png')])
                info["categories"][cat] = {
                    "file_count": img_count,
                    "has_preview": img_count > 0
                }
    except:
        pass
    return info


def get_filesystem_info():
    """获取磁盘信息"""
    try:
        result = subprocess.run(
            ["wmic", "logicaldisk", "get", "size,freespace,caption",
             "/format:csv,noheader"],
            capture_output=True, text=True, timeout=10
        )
        disks = []
        for line in result.stdout.strip().split("\n"):
            parts = line.strip().split(",")
            if len(parts) >= 4:
                node, caption, free_str, size_str = parts[0], parts[1], parts[2], parts[3]
                try:
                    free_gb = int(free_str) / (1024**3)
                    total_gb = int(size_str) / (1024**3)
                    disks.append({
                        "drive": caption.strip(),
                        "free_gb": round(free_gb, 1),
                        "total_gb": round(total_gb, 1),
                        "used_percent": round((1 - int(free_str) / int(size_str)) * 100, 1)
                    })
                except:
                    pass
        return disks
    except:
        return []


class MonitorHandler(http.server.SimpleHTTPRequestHandler):
    """HTTP 请求处理器"""

    def log_message(self, format, *args):
        # 静默日志
        pass

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            # 返回仪表盘 HTML
            html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "monitor_dashboard.html")
            if os.path.exists(html_path):
                with open(html_path, "r", encoding="utf-8") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(content.encode("utf-8"))
            else:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"monitor_dashboard.html not found. Run from D:\\code\\Dinomaly\\")

        elif self.path == "/api/status":
            # 返回所有状态信息
            data = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "gpu": get_gpu_info(),
                "log": get_training_log(),
                "visualize": get_visualize_info(),
                "disks": get_filesystem_info(),
            }
            self._json_response(data)

        elif self.path.startswith("/api/preview/"):
            # 返回可视化预览图（取每类前3张 cam 图）
            cat = self.path.replace("/api/preview/", "")
            cat_dir = os.path.join(VISUALIZE_DIR, cat)
            if os.path.isdir(cat_dir):
                cam_files = sorted([f for f in os.listdir(cat_dir) if f.endswith("_cam.png")])[:3]
                if cam_files:
                    filepath = os.path.join(cat_dir, cam_files[0])
                    try:
                        with open(filepath, "rb") as f:
                            img_data = f.read()
                        self.send_response(200)
                        self.send_header("Content-Type", "image/png")
                        self.send_header("Content-Length", len(img_data))
                        self.end_headers()
                        self.wfile.write(img_data)
                        return
                    except:
                        pass
            self.send_response(404)
            self.end_headers()

        else:
            self.send_response(404)
            self.end_headers()

    def _json_response(self, data):
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False, default=str).encode("utf-8"))


def main():
    handler = MonitorHandler
    with socketserver.TCPServer(("0.0.0.0", PORT), handler) as httpd:
        print(f"")
        print(f"  ========================================")
        print(f"   训练监控面板已启动!")
        print(f"   打开浏览器访问: http://localhost:{PORT}")
        print(f"  ========================================")
        print(f"")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
