# Raw-data recorder

Saves every MegaTiming response for Play Arena (the `running.php` data and laps feeds), so live races can be replayed exactly, timed against video, and used as training data later. The page itself only keeps a per-session summary in browser storage.

    python3 recorder/record.py                  # runs until Ctrl+C
    python3 recorder/record.py --hours 10-23    # only poll 10:00–23:00 local time
    python3 recorder/record.py --once           # one snapshot, to test
    python3 recorder/record.py --summary data/raw/2026-12-12.jsonl.gz

- Standard library only, any Python 3.9+.
- Polls every 2.5 s while a race runs, every 15 s otherwise (like the page).
- Writes `data/raw/YYYY-MM-DD.jsonl.gz` (git-ignored), one JSON line per poll: `{"t": unix time, "host", "data", "laps"}`. A response identical to the last is stored as `{"t", "same": true}`, so a day is a few MB.
- Network errors are logged as `{"t", "error"}` lines and polling continues.

## Keep it running on a Mac (launchd)

Save as `~/Library/LaunchAgents/local.playarena.recorder.plist`, replacing `/PATH/TO` with this repo's folder:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>local.playarena.recorder</string>
  <key>ProgramArguments</key><array>
    <string>/usr/bin/python3</string><string>/PATH/TO/recorder/record.py</string><string>--hours</string><string>10-23</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardErrorPath</key><string>/tmp/playarena-recorder.log</string>
  <key>StandardOutPath</key><string>/tmp/playarena-recorder.log</string>
</dict></plist>
```

Then `launchctl load ~/Library/LaunchAgents/local.playarena.recorder.plist`. It only records while the Mac is awake; an always-on machine (Raspberry Pi, small VPS) is better for full coverage.
