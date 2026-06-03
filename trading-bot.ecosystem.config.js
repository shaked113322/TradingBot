// PM2 config for the Python trading bot.
// Separate file from the news-bot's ecosystem — it does NOT touch news-bot.
// Start with:  pm2 start trading-bot.ecosystem.config.js
module.exports = {
  apps: [
    {
      name: "trading-bot",
      script: "run.py",
      // Use the bot's OWN virtualenv python — never the system python.
      interpreter: "/root/TradingBot/venv/bin/python",
      cwd: "/root/TradingBot",
      // Safety net: if the bot alone ever exceeds this, PM2 restarts ONLY it,
      // protecting the news-bot and the box. Normal peak is ~476MB, so 700M
      // gives headroom without tripping on normal operation.
      max_memory_restart: "700M",
      autorestart: true,
      // Don't hammer-restart in a crash loop.
      min_uptime: "30s",
      max_restarts: 10,
      restart_delay: 5000,
      env: {
        PYTHONUNBUFFERED: "1",
        TERM: "xterm"
      }
    }
  ]
};
