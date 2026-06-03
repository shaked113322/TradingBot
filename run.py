"""
One-command launcher.

    py run.py

Runs the trading bot in the foreground. Ctrl-C / closing the window stops it.
(The web dashboard was removed — this just runs the bot.)
"""
import main

if __name__ == "__main__":
    main.main()
