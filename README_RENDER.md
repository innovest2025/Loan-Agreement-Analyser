# Render Deployment

## Before deployment
1. Run `supabase_render_migration.sql` in Supabase SQL Editor.
2. In Supabase Storage, create a **private** bucket named `loan-analysis-files`.
3. Push this folder to a private GitHub repository. Do not commit `.env`.

## Deploy on Render
1. Render Dashboard -> New -> Blueprint.
2. Connect the GitHub repository containing `render.yaml`.
3. Add secret values when prompted:
   - `SUPABASE_URL`
   - `SUPABASE_SERVICE_ROLE_KEY`
   - `OPENROUTER_API_KEY`
   - `APP_PUBLIC_URL` after the first deploy (your onrender.com URL)
4. Deploy. The health endpoint is `/health`.

## AI provider
Render uses OpenRouter because it cannot reach Ollama on your laptop. Local development may set `REPORT_LLM_PROVIDER=ollama`. Scores remain rule-based; the model only writes plain-language explanations.

## Storage
Complete reports are stored as JSONB in Supabase. Original uploads and generated PDFs are optionally stored in the private Supabase bucket, so they survive Render restarts. Graphs and JSON downloads can be reconstructed from saved reports.

## GoDaddy domain
After the Render URL works, add your domain in Render Settings -> Custom Domains. Follow the DNS values Render shows. Usually `www` is a CNAME to the onrender.com hostname, while the root domain uses Render's instructed A/ANAME value. Render provisions HTTPS automatically.
