# Human study (RQ3)

Every participant rates one of two batches: 23 images, two questions each, about 10 minutes. `build.py` draws the images and writes the website.

1. `python build.py <output dir> <evaluation json> MODUS=<folder> Mimicry=<folder> GIFTbench=<folder>`. `site/` is the website, `key.csv` stays private until the study is over.
2. Create a Google Sheet, Extensions > Apps Script, paste `endpoint.gs`. Deploy > New deployment > Web app (execute as: me, access: anyone).
   Copy the `/exec` URL into `site/config.js`.
3. For Besample, add the script property `BESAMPLE_BKEY` (Project Settings > Script properties). Participants with `?battempt=..&bnum=..&bpid=..` in the link get a
   completion code and are sent back. Other providers: `?pid=<id>`. `?batch=1` or `?batch=2` fixes the batch, otherwise the one with fewer participants is used.
4. Publish `site/` with GitHub Pages.
