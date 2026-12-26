# Deploying the web app (free)

The hosted version runs in one Docker container: Node serves the React app and the API, and starts the
Python agent for each run. Locally the agent uses Ollama; online it uses **Groq's free API tier**, because
a free server is far too small to run an 8B model.

| Piece | Free option | Notes |
|---|---|---|
| Hosting | **Render** free web service (Docker) | Free, no card. 512 MB RAM and a small share of a CPU, so runs are slower than on a laptop. Sleeps after 15 idle minutes and wakes on the next visit (about a minute). |
| Hosting, alternative | AWS EC2 | Good AWS practice; needs a card. Check what your account's free offer covers, and set a billing alert. |
| Not used | Hugging Face Spaces | Since 2026, Docker Spaces need a paid PRO plan; only static Spaces are free. |
| LLM | **Groq** free tier | Fast (a run takes well under a minute), rate-limited per minute and per day. |

`PUBLIC_MODE=1` (set in the Dockerfile) protects the free quota: 10 runs per visitor per hour, 15 LLM runs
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

Create an empty repository on github.com (no README or .gitignore), then:
```powershell
git remote add origin https://github.com/<you>/energy-forecast-agent.git
git push -u origin main
```

## 3a. Deploy on Render (recommended, free)

1. Open https://render.com/deploy?repo=https://github.com/SarahGit345/energy-forecast-agent
   (for your own fork, replace the repo URL) and sign in with GitHub.
2. Render reads `render.yaml`: one free web service built from the `Dockerfile`.
   When it asks for `GROQ_API_KEY`, paste your Groq key. It is stored as a secret on Render.
3. Click **Deploy**. The first build takes about 5-10 minutes. The site goes live at
   `https://energy-forecast-agent.onrender.com` (or a similar name if that one is taken).

Every push to `main` redeploys automatically.

## 3b. Or deploy on AWS EC2

1. In the EC2 console, launch an instance: **Ubuntu 24.04**, a small type your free offer covers
   (e.g. `t3.micro`), and a security group allowing **HTTP (port 80)** and SSH from your IP.
2. Connect (EC2 Instance Connect in the browser is simplest) and run:
   ```bash
   sudo apt-get update && sudo apt-get install -y docker.io git
   sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile  # 1 GB RAM needs swap to build
   git clone https://github.com/<you>/energy-forecast-agent.git && cd energy-forecast-agent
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
- The free Render server is small: a rules-only run takes longer than on a laptop, and the first visit after
  a quiet spell waits about a minute for the server to wake up.
- Free-tier limits: if Groq's daily quota or the app's own daily cap runs out, AI mode is switched off
  until the next day. Rules-only mode always works.
