-- Run in Supabase SQL Editor.
alter table public.loan_analysis_history add column if not exists run_id text;
alter table public.loan_analysis_history add column if not exists created_at timestamptz not null default now();
alter table public.loan_analysis_history add column if not exists legality_report jsonb;
alter table public.loan_analysis_history add column if not exists rbi_report jsonb;
alter table public.loan_analysis_history add column if not exists rubric_report jsonb;
alter table public.loan_analysis_history add column if not exists combined_report jsonb;
alter table public.loan_analysis_history add column if not exists original_storage_path text;
alter table public.loan_analysis_history add column if not exists pdf_storage_path text;
create unique index if not exists loan_analysis_history_run_id_idx on public.loan_analysis_history(run_id) where run_id is not null;
notify pgrst, 'reload schema';

-- Create a PRIVATE Storage bucket named loan-analysis-files in the Supabase dashboard.
