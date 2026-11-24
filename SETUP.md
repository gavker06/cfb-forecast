# Putting Gridiron Forecast online (Mac, about 15 minutes)

You need: a GitHub account (you have one), your CFBD API key, and the free GitHub Desktop app.

## 1. Publish the folder to GitHub
1. Unzip `cfb-forecast.zip` onto your Desktop. You get a folder called `cfb-forecast`.
2. Install GitHub Desktop from desktop.github.com and sign in.
3. In GitHub Desktop: **File → Add Local Repository…** and choose the `cfb-forecast` folder.
   When it says the folder isn't a Git repository, click **create a repository**, then **Create Repository**.
4. Click **Commit to main** (bottom left), then **Publish repository**.
5. In the publish window, **uncheck "Keep this code private"** (free GitHub Pages hosting needs a public repo; your API key stays secret either way), then click **Publish Repository**.

Check on github.com that the repo shows a `.github` folder. That folder holds the scheduler.
It's hidden in Finder, which is normal.

## 2. Add your API key as a secret
On the repo page: **Settings → Secrets and variables → Actions → New repository secret**
- Name: `CFBD_API_KEY`
- Secret: paste your CFBD key
- Click **Add secret**

## 3. Allow the job to save its results
**Settings → Actions → General → Workflow permissions → Read and write permissions → Save.**

## 4. Run it once by hand
**Actions** tab (enable workflows if it asks) → **Update predictions** → **Run workflow** → green button.
The first run takes a few minutes: it downloads 2018 onward once, trains the model, and writes
the predictions. A green check means it worked. A red X means open the run, click the failed step,
and send me the error text (never your key).

## 5. Turn on the website
**Settings → Pages → Build and deployment → Source: Deploy from a branch → Branch: `main`, folder `/docs` → Save.**
After a minute or two your site is live at:

    https://YOUR-GITHUB-USERNAME.github.io/cfb-forecast/

## After that, it runs itself
- Every day at 6 AM Central, plus Saturday midday and evening and early Sunday morning, GitHub
  refreshes the data, rebuilds the picks, grades finished games, and updates the site.
- Use **Run workflow** any time you want an immediate refresh (each run costs about 4 API requests
  of your 1,000 free monthly requests; scheduled runs total roughly 175 a month).
- The Track record tab fills in as games finish. Postseason and playoff games show up in
  "Playoff & bowls" automatically once CFBD lists them.

## Troubleshooting
- **Red X with "401":** the secret name or value is wrong. Re-add `CFBD_API_KEY`.
- **Red X with "429":** the monthly quota is used up. It resets next month.
- **"Permission denied" when saving results:** redo step 3.
- **Site shows "Couldn't load predictions":** run the workflow once (step 4), and make sure Pages
  points at `main` and `/docs`.
- **Don't want it running in the offseason:** Actions tab → Update predictions → ⋯ → Disable workflow.

## Files
- `cfb_predictor.py`: the model and the update job
- `playoff.py`: the playoff odds simulator
- `.github/workflows/update.yml`: the schedule
- `docs/`: the website and the files the job rewrites (`predictions.json`, `record.json`, `log.json`, `teams.json`)
- `tests/`: offline self-checks (`python3 tests/test_pipeline.py`, `python3 tests/test_playoff.py`)

## Updating an existing repo with a new version of these files
1. In GitHub Desktop click **Fetch origin**, then **Pull origin** if it appears. (The scheduled job saves new
   files to GitHub, so your computer's copy can be behind.)
2. Unzip the new zip and copy everything over your `cfb-forecast` folder, replacing files when asked.
3. Back in GitHub Desktop you'll see the changed files. Type a short summary (like "Add playoff odds"), click
   **Commit to main**, then **Push origin**.
4. On github.com: **Actions → Update predictions → Run workflow** to refresh right away.
Ignore stray files such as `.project` that your computer creates; don't commit them.

## Playoff odds
The job also writes `docs/playoff.json` (chance of making the playoff, getting a bye, winning each round, plus a
projected bracket). If that step ever fails, the rest of the site keeps updating and the log shows a warning.
After the committee sets the field (Dec. 6), the odds panel steps aside and the real playoff games get predictions.
