# Deploying the trading bot to a Linux VPS

A Linux VPS is actually *better* than your Windows machine for this — there's no
Smart App Control to block pandas, and it runs 24/7 without your PC being on.

The bot decides market hours in US/Eastern explicitly (`now_et()`), so it trades
at the correct times no matter what timezone the VPS is in.

---

## 1. Get a VPS

Any Ubuntu 22.04 / 24.04 box works. **Pick at least 2 GB RAM** — XGBoost + PyTorch
(used by the PPO model) can run out of memory during training on a 1 GB box.

Good cheap options: Hetzner (CX22 ~€4/mo), DigitalOcean, Vultr, AWS Lightsail.
Create the server, note its IP, and make sure you can SSH in.

## 2. Install system packages

```bash
ssh root@YOUR_VPS_IP
adduser trader && usermod -aG sudo trader   # optional: run as non-root
su - trader
sudo apt update && sudo apt install -y python3 python3-venv python3-pip rsync
```

## 3. Copy the bot to the VPS

From your **Windows machine** (PowerShell, in the TradingBot folder). This copies
the code AND the files that hold your learning so it continues where it left off:

```powershell
# scp is built into Windows 10/11
scp -r `
  *.py requirements.txt trading-bot.service `
  .env ml_models ml_trades.csv ml_model.pkl `
  trader@YOUR_VPS_IP:/home/trader/TradingBot/
```

> **Critical for learning persistence:** `ml_models/` (the trained XGBoost + PPO
> models), `ml_trades.csv` (the trade history retraining learns from), and `.env`
> (your Alpaca keys) MUST be copied. Without them the bot starts learning from
> zero. Do **not** put `.env` or the models in a public git repo.

## 4. Create the Python environment

```bash
cd /home/trader/TradingBot
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt        # installs torch CPU build — takes a few min
mkdir -p logs
```

## 5. Test it runs

```bash
python run.py
```

You should see the bot boot, load the models ("Loaded models from disk..."), and
start scanning. Watch for errors. Press **Ctrl-C** to stop once it looks healthy.

## 6. Run it as a service (auto-start + auto-restart)

```bash
sudo cp trading-bot.service /etc/systemd/system/trading-bot.service
sudo systemctl daemon-reload
sudo systemctl enable --now trading-bot
```

It now starts on boot and restarts automatically if it crashes.

## 7. Watch it

```bash
sudo systemctl status trading-bot        # is it running?
tail -f /home/trader/TradingBot/logs/service.log     # live console output
tail -f /home/trader/TradingBot/logs/$(date +%F).log # the dated trade log
```

Stop / restart:
```bash
sudo systemctl stop trading-bot
sudo systemctl restart trading-bot
```

---

## Updating the bot later

When you change code locally, re-copy just the `.py` files and restart:

```powershell
scp *.py trader@YOUR_VPS_IP:/home/trader/TradingBot/
```
```bash
sudo systemctl restart trading-bot
```

## Keeping learning safe

The models retrain on the VPS and overwrite `ml_models/` + `ml_trades.csv` there.
To back them up (or pull them to another machine), copy them back down:

```powershell
scp -r trader@YOUR_VPS_IP:/home/trader/TradingBot/ml_models ./ml_models_backup
scp trader@YOUR_VPS_IP:/home/trader/TradingBot/ml_trades.csv ./ml_trades_backup.csv
```
