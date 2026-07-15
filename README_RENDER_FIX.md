# Render upload and graph fix

This version fixes:

- New upload processing on Render.
- Runtime-generated graph URLs.
- Reopening old Supabase analyses after Render restarts.
- JSON report downloads from runtime storage.
- Writable temporary storage on Render.

## Required Render environment variables

SUPABASE_URL
SUPABASE_SERVICE_ROLE_KEY
SUPABASE_HISTORY_TABLE=loan_analysis_history
SUPABASE_STORAGE_BUCKET=loan-analysis-files
ENABLE_SUPABASE_STORAGE=true
FLASK_SECRET_KEY
REPORT_LLM_PROVIDER=openrouter
OPENROUTER_API_KEY
OPENROUTER_REPORT_MODEL

## Required Supabase setup

1. Run `supabase_render_migration.sql`.
2. Create a private Storage bucket named `loan-analysis-files`.
3. Redeploy the latest commit.

Generated graphs are rebuilt from the JSONB reports stored in Supabase and
served through `/generated/<filename>`.
