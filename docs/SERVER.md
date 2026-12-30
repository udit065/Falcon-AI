# Run Falcon without a laptop

A small rented Linux server can run Falcon day and night. It needs Python 3.12 or newer, about 4 GB of memory and 20 GB of disk (estimates, not measured). No browser and no Windows are needed. The server's own time zone does not matter: Falcon works in Indian time.

Rent one that only you can reach, and keep the market data private: Upstox allows it for your own use only.

## Set up

As an ordinary user named `falcon`, not as root:

```
git clone https://github.com/udit065/Falcon-AI.git ~/falcon-ai
cd ~/falcon-ai
python3 -m venv .venv
.venv/bin/pip install -e ".[web,stream]"
cp .env.example .env
chmod 600 .env
nano .env              # the Upstox token, the Telegram bot token and the chat id
```

To keep the prices already collected on a PC, close Falcon there and copy its `var/falcon.sqlite` to `~/falcon-ai/var/` before the first start. Run Falcon in one place only: two copies send every alert twice and count Upstox's request limit separately.

## Start it with the server

Save this as `/etc/systemd/system/falcon.service`:

```
[Unit]
Description=Falcon AI (paper trading)
After=network-online.target
Wants=network-online.target

[Service]
User=falcon
WorkingDirectory=/home/falcon/falcon-ai
ExecStart=/home/falcon/falcon-ai/.venv/bin/python -m falcon.start --unattended
Restart=on-failure
RestartSec=60
TimeoutStopSec=60

[Install]
WantedBy=multi-user.target
```

Then:

```
sudo systemctl daemon-reload
sudo systemctl enable --now falcon
journalctl -u falcon -f          # what it says
```

## See the dashboard

The dashboard listens only inside the server and has no password, so never open its port to the internet. From your own computer:

```
ssh -L 8501:localhost:8501 falcon@YOUR-SERVER
```

Leave that window open and go to http://localhost:8501. For scans and alerts only, add `--no-dashboard` to `ExecStart`.
