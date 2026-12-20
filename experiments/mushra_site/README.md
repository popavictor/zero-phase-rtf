# MUSHRA listening test – deployment

Static site (HTML + JavaScript + WAV files) plus one small PHP script that stores the results.

## Put it online
1. Copy the whole folder `mushra_site/` to the web server, e.g. as `https://<server>/<name>/`
   (FTP / cPanel file manager). Keep the folder structure: `index.html`, `mushra.js`, `style.css`,
   `config.js`, `save.php`, `audio/…`, `results/`.
2. The server must run PHP (any version ≥ 7). The folder `results/` must be writable by the user
   that runs PHP (for example `www-data`: `chgrp www-data results; chmod 2770 results`).
3. Check that `results/` is not readable from the web: open `https://<server>/<name>/results/` in
   a browser. You must get "403 Forbidden" (the included `.htaccess` does this on Apache/LiteSpeed;
   on nginx ask the host to deny that folder).
4. Do a test run yourself: complete the test once and check that a `.json` file appears in
   `results/`. Delete that file afterwards.

If PHP is not available, the site still works: at the end the participant sees a
"Download results" button and is asked to e-mail the file.

## Collect the results
Download all `results/*.json` files into `experiments/listening_results/` and run

    python experiments/rev_mushra_analysis.py experiments/listening_results

## What the participant does (≈ 20 min)
consent → 5 questions → level adjustment → instructions → 1 training trial → 8 trials (random
order, conditions in random order, labelled A–I) → comments → submit.
Rules enforced: every version must be played; at least one version must be rated 100.

## Changing things
- Texts: `mushra.js`, object `T` (English and Romanian).
- Stimuli/trials: regenerate with `python experiments/rev_listening.py export --wav-dir …`
  (writes `audio/` and `config.js`).
