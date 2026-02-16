#!/bin/bash
sudo systemctl status jumabot
echo "
echo === LAST 20 LOG LINES ===
tail -20 ~/jumabot/bot.log 2>/dev/null || echo No logs yet
