# Deploying the completion API

The serving image (`Dockerfile`) runs the FastAPI app that backs
`POST /api/completion` and the `/api/explore` endpoints. It installs only the
project's runtime `dependencies` with CPU-only torch. The acquisition,
enrichment and notebook packages live in the `pipeline` dependency group, which
`uv sync` still installs by default for local work.

## What the container needs

- **Memory:** about 3 GB. The query embedding model
  (`Qwen/Qwen3-Embedding-0.6B`) runs in-process and is baked into the image.
- **The SQLite database:** mount the directory holding `new4.db` at
  `/app/data`. It must be writable by uid 1000, because startup creates any
  missing tables. The database is not part of the image.
- **An answer model:** Ollama is not in the image. Use the OpenAI adapter
  against an OpenAI-compatible API. See `.env.example`.

## Oracle Cloud Always Free (Ampere A1)

The Always Free A1 allowance (2 OCPUs, 12 GB RAM, 200 GB block storage) fits
the API with room to spare. Instances must be created in the tenancy's home
region.

1. Create a `VM.Standard.A1.Flex` instance with Ubuntu, 2 OCPUs and 12 GB.
   Open ports 80 and 443 in the subnet's security list and in the instance
   firewall:

   ```sh
   sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
   sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
   sudo netfilter-persistent save
   ```

2. Install Docker and the compose plugin, then clone the repository.
3. Copy the database to the VM:

   ```sh
   sudo mkdir -p /srv/policy-tracer/data && sudo chown 1000:1000 /srv/policy-tracer/data
   rsync -P data/new4.db ubuntu@<vm>:/srv/policy-tracer/data/
   ```

4. Create `.env` in the repository root from `.env.example` and set
   `OPENAI_API_KEY`.
5. Point a DNS name at the VM, put it in `deploy/Caddyfile`, and start:

   ```sh
   cd deploy && docker compose up -d --build
   ```

The image is built for the machine that builds it, so building on the VM gives
an arm64 image. To build elsewhere, use
`docker buildx build --platform linux/arm64 .`.

## Frontend

Deploy `frontend/` (Next.js) to any Node host, such as Vercel, and set
`COMPLETION_API_BASE_URL` to the API's HTTPS URL.

## Before exposing it publicly

Every completion request spends answer-model quota, and the API has no
authentication or rate limiting yet. Add one before sharing the URL widely.
