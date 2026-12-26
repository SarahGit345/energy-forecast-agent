# Deploying the web app (free)

The hosted version runs in one Docker container: Node serves the React app and the API, and starts the
Python agent for each run. Locally the agent uses Ollama; online it uses **Groq's free API tier**, because
a free server is far too small to run an 8B model.

| Piece | Free option | Notes |
|---|---|---|
| Hosting | **Hugging Face Spaces** (Docker) | Free, no card. 2 CPUs, 16 GB RAM. Sleeps after 48 h without visitors and wakes on the next visit (~1 min). |
| Hosting, alternative | AWS EC2 | Good AWS practice; needs a card. Check what your account's free offer covers, and set a billing alert. |
| LLM | **Groq** free tier | Fast (a run takes well under a minute), rate-limited per minute and per day. |

`PUBLIC_MODE=1` (set in the Dockerfile) protects the free quota: 10 runs per visitor per hour, 25 LLM runs
per day, 5 MB uploads, and runs deleted after an hour. Change these with environment variables
(`RUNS_PER_HOUR`, `LLM_RUNS_PER_DAY`, `MAX_UPLOAD_MB`, `KEEP_RUNS_MINUTES`).

## 1. Get a free Groq API key

1. Sign up at https://console.groq.com and create a key under **API Keys**.
2. Try it locally first. In `.env` set:
   ```
   LLM_PROVIDER=groq
   GROQ_API_KEY=gsk_...your key...
   ```
   then `cd web; npm start`, open http://localhost:3001, and run the agent in **AI agent** mode.
   Set `LLM_PROVIDER=ollama` again afterwards if you want the local model back.

The key lives only in `.env` (never committed) or in the host's secret settings. The browser never sees it.

## 2. Put the code on GitHub

```powershell
git init
git lfs install
git add .
git commit -m "Energy Forecast Agent"
```
Create an empty repository on github.com, then:
```powershell
git branch -M main
git remote add origin https://github.com/<you>/energy-forecast-agent.git
git push -u origin main
```

## 3a. Deploy on Hugging Face Spaces (recommended)

1. Create an account at https://huggingface.co and an **access token** with *write* permission
   (Settings → Access Tokens).
2. **New Space** → name it `energy-forecast-agent` → SDK **Docker** → template **Blank** → **Public**.
3. In the Space: **Settings → Variables and secrets → New secret**: name `GROQ_API_KEY`, value your key.
4. Push the code (use your HF username, and the token as the password):
   ```powershell
   git remote add space https://huggingface.co/spaces/<you>/energy-forecast-agent
   git push space main
   ```
5. The Space builds the Docker image (5–10 minutes the first time) and goes live at
   `https://huggingface.co/spaces/<you>/energy-forecast-agent`.

The block at the top of `README.md` (between the `---` lines) is the Space's configuration.

To update the site later: commit, then `git push origin main` and `git push space main`.

## 3b. Or deploy on AWS EC2

1. In the EC2 console, launch an instance: **Ubuntu 24.04**, a small type your free offer covers
   (e.g. `t3.micro`), and a security group allowing **HTTP (port 80)** and SSH from your IP.
2. Connect (EC2 Instance Connect in the browser is simplest) and run:
   ```bash
   sudo apt-get update && sudo apt-get install -y docker.io git git-lfs
   sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile  # 1 GB RAM needs swap to build
   git clone https://github.com/<you>/energy-forecast-agent.git && cd energy-forecast-agent && git lfs pull
   sudo docker build -t efa .
   sudo docker run -d --restart unless-stopped -p 80:7860 -e GROQ_API_KEY=gsk_... --name efa efa
   ```
3. Open `http://<instance public IP>`. Stop or terminate the instance when you no longer need it.

## Run the container locally (needs Docker Desktop)

```powershell
docker build -t efa .
docker run -p 7860:7860 -e GROQ_API_KEY=gsk_... efa      # then open http://localhost:7860
```

## What the online demo can't do

- The AI agent runs on Groq's `openai/gpt-oss-120b`, not the local `qwen3:8b` that the evaluation in the
  README measured. The app labels which model ran.
- Free-tier limits: if Groq's daily quota or the app's own daily cap runs out, AI mode is switched off
  until the next day. Rules-only mode always works.
