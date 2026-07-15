# Loan Contract Scorer — Supabase History Fix

1. Keep `.env` in the same folder as `app.py`.
2. Copy `.env.example` to `.env` and add your actual credentials.
3. Run `supabase_schema.sql` once in Supabase SQL Editor.
4. Install dependencies: `pip install -r requirements.txt`
5. Start: `python app.py`

At startup the terminal must show:

- `Supabase URL loaded: True`
- `Supabase key loaded: True`
- `Supabase status: connected`

After every successful analysis, a row is inserted into `loan_analysis_history` and the unchanged sidebar reloads newest records first.
