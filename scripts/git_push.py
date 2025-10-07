import os
import subprocess
import sys


def run(cmd: str) -> int:
    print(f"$ {cmd}")
    proc = subprocess.run(cmd, shell=True)
    return proc.returncode


def main():
    repo_url_base = "github.com/jamesdingAI/quant_stock_agent.git"
    user = os.getenv("GITHUB_USER")
    pat = os.getenv("GITHUB_PAT")

    if not user or not pat:
        print("[ERROR] 未检测到环境变量 GITHUB_USER 或 GITHUB_PAT。")
        print("请在 PowerShell 中设置：")
        print("  $env:GITHUB_USER='你的GitHub用户名'")
        print("  $env:GITHUB_PAT='你的GitHub Personal Access Token'  (需包含 repo 权限)")
        print("然后再次运行： .\\.venv311\\Scripts\\python.exe scripts\\git_push.py")
        sys.exit(1)

    # 使用 HTTPS + PAT 的方式配置远程并推送
    remote_url = f"https://{user}:{pat}@{repo_url_base}"
    print("[INFO] 准备推送到:", remote_url.replace(pat, "****"))

    # 切换主分支为 main
    run("git branch -M main")

    # 重新设置远程地址
    run("git remote remove origin")
    rc = run(f"git remote add origin {remote_url}")
    if rc != 0:
        print("[WARN] 添加远程地址失败，尝试 set-url 方式...")
        run(f"git remote set-url origin {remote_url}")

    # 推送到远程
    rc = run("git push -u origin main")
    if rc != 0:
        print("[ERROR] 推送失败，请检查网络、PAT 权限或仓库是否存在并有权限。")
        print("若网络阻断，可改用 SSH：配置 ~/.ssh/id_ed25519，并在 GitHub 添加公钥后设置远程为 git@github.com:jamesdingAI/quant_stock_agent.git")
        sys.exit(rc)
    else:
        print("[OK] 推送成功。请在 GitHub 仓库查看提交记录。")


if __name__ == "__main__":
    main()