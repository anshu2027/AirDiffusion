# Security

## How airdiffusion protects you

- **Local only.** The web UI listens on `127.0.0.1`, so other computers cannot connect to it. Do not
  make it reachable from a network (no port forwarding, reverse proxies or tunnels): it is built for
  one person on one computer.
- **Access token.** Every start creates a new random token. The browser gets it once from the link
  printed in the console and keeps it in a cookie that only this page can read. Requests without it
  are refused. Commands also need the token in a request header and a matching origin, so other
  websites open in your browser cannot drive airdiffusion. The Host header is checked against
  DNS-rebinding attacks.
- **Strict page policy.** The page loads nothing from the internet, cannot be framed by other sites,
  and only talks to airdiffusion itself (Content-Security-Policy).
- **Safe model loading.** Only `.safetensors` weights are read; pickle files (`.bin`, `.pt`,
  `.ckpt`), which can run code, are never downloaded or loaded. Safetensors headers are validated
  (offsets, sizes, data types, shard names that point outside the model folder). Model configs may
  only name diffusers / transformers classes; remote code is refused.
- **Uploads are checked.** Reference images are size-limited and decoded with Pillow's limits; the
  outputs folder is the only place files are served from.
- **No telemetry** from airdiffusion, and the telemetry of the Hugging Face libraries is switched off.

## Good practice

- Download models only from publishers you trust, and keep your Hugging Face token private (never
  paste it into issues or screenshots).
- Keep your GPU driver, Python and the installed libraries up to date (run the installer again).
- Images contain their prompt and settings as PNG metadata. Remove it before sharing if needed.

## Reporting a vulnerability

Please report security problems **privately**, not in a public issue: use GitHub's
**"Report a vulnerability"** button on the repository's *Security* tab (private vulnerability
reporting). Include the airdiffusion version (`python -m airdiffusion --version`), your operating
system, and the steps to reproduce. Do not include private images, prompts or access tokens.
