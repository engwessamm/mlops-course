# Setup: do this before the first session

Do this at home, with good internet. It takes about 30 minutes. At the end you send your instructor one screenshot, **at least one day before the session**.

---

## Option A: your own laptop (use this)

### 1. Install

- **Python 3.11** from python.org/downloads (3.11, not the newest). While installing, tick **Add python.exe to PATH**.
- **Git** from git-scm.com, default options.
- **VS Code** from code.visualstudio.com, then in **Extensions** (Ctrl+Shift+X) install **Python** and **Jupyter**, both by Microsoft.
- A **GitHub account** on github.com. You need it in the last lab.

### 2. The project

Unzip `mlops-course.zip` so the folder is **`C:\mlops-course`** (no spaces in the path).

In VS Code: **File → Open Folder** → `C:\mlops-course`, then **Terminal → New Terminal**. If it says `powershell`, click the arrow next to **+** and choose **Git Bash**.

```bash
py -3.11 -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
pip install -e ".[dev,tracking]"
pip install notebook
```

On Mac or Linux use `python3.11 -m venv .venv` and `source .venv/bin/activate`.

### 3. Tell Git who you are (once per laptop)

```bash
git config --global user.name "Your Name"
git config --global user.email "the-email-of-your-github-account"
git config --global core.autocrlf input
git init -b main
git add .
git commit -m "Starter project"
```

### 4. Check

```bash
python --version
python -c "import sklearn, mlflow, pytest; print('ok')"
```

You should see **Python 3.11.x** and **ok**. Send a screenshot of these two lines to your instructor.

### Every time you open the project later

Open the folder in VS Code, open a **Git Bash** terminal, and run:

```bash
source .venv/Scripts/activate
```

You should see `(.venv)` at the start of the line.

### Laptop problems

| What you see | What to do |
|---|---|
| `python` opens the Microsoft Store | Windows Settings → Apps → Advanced app settings → App execution aliases → turn off both `python` entries. Reopen the terminal. |
| `py: command not found` | Use `python -m venv .venv` instead, after checking `python --version` says 3.11. |
| `python --version` says 3.12, 3.13 or 3.14 | Install 3.11 as well, then use `py -3.11 -m venv .venv`. |
| `(.venv)` is not at the start of the line | Run `source .venv/Scripts/activate` again, in every new terminal. |
| `pip install` fails halfway | Check your internet, then run the same command again. |
| VS Code offers to **Reopen in Container** | Click the X. That is for Option B only. |

Still stuck? Send your instructor a screenshot of the error, or use Option B.

---

## Option B: GitHub Codespaces (only if the laptop setup does not work)

You need a browser and a GitHub account. Nothing is installed on your laptop, but you need internet for the whole session.

1. Open the course template link your instructor sends you.
2. Click **Use this template → Create a new repository**. Name it `mlops-course`, choose **Private**, and click **Create repository**.
3. On your new repository, click **Code → Codespaces → Create codespace on main**.
4. Wait 2 to 3 minutes. VS Code opens in the browser and installs everything by itself. It is done when the terminal at the bottom shows a prompt and no more text is scrolling.
5. In that terminal, run the two check commands from step 4 above and send the screenshot.

To come back later, go to **github.com/codespaces** and open the same codespace. Your files are kept. A free personal account includes enough hours each month for this course, and an idle codespace stops by itself.
