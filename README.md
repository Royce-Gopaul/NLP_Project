# Music website: how to put it on GitHub Pages

This is the easiest way. It takes about 5 minutes, needs no command line, and everything happens in your browser.

## What is in this folder

```
README.md        <- this file
website/         <- the website (upload the things INSIDE this folder)
  index.html
  assets/        (images)
  documents/     (proposal.pdf, midterm-presentation.pptx)
extras/          <- optional one-command upload script (see the end)
```

## Step by step

**1. Unzip** `music-website-package.zip` on your computer.

**2. Make a GitHub account** at https://github.com if you don't have one, and log in.

**3. Create a new repository**
- Click the **+** (top right) and then **New repository**.
- Repository name: `music-analysis` (any name works).
- Choose **Public**.
- Click **Create repository**.

**4. Upload the website files**
- On the new, empty repository page, click the link **uploading an existing file**.
- Open the `website` folder on your computer. Select everything **inside** it (`index.html`, `assets`, `documents`) and drag it into the GitHub page.
- Wait until all files finish uploading.
- Scroll down and click **Commit changes**.

> Important: drag the things *inside* `website`, not the `website` folder itself. `index.html` must sit at the very top of the repository, or the site shows a 404 page.

**5. Turn on GitHub Pages**
- In the repository, click **Settings**, then **Pages** in the left menu.
- Under **Build and deployment**, set **Source** to **Deploy from a branch**.
- Set **Branch** to `main` and the folder to `/ (root)`, then click **Save**.

**6. Open your site**
Wait 1 to 2 minutes and refresh the Pages settings page. A link appears at the top:

```
https://YOUR-USERNAME.github.io/music-analysis/
```

That is your website. Share that link.

## Add your teammates

Repository **Settings → Collaborators → Add people**. Only people you add can change the site.

## Update the site later

- **Change a file:** open it in the repository, click the pencil icon, edit, and click **Commit changes**.
- **Add or replace a file:** open the folder (for example `documents`), click **Add file → Upload files**, drop the file in, and commit.
- **Add to the process log or documents:** open your site with `?edit=1` at the end of the link, for example `https://YOUR-USERNAME.github.io/music-analysis/?edit=1`. Fill in the form, press **Copy code**, then edit `index.html` on GitHub, find `TEAM LOG` near the bottom, and paste the line into the matching list (`PROCESS`, `DOCS` or `CODE`).

Changes go live about a minute after you commit.

## If something goes wrong

| What you see | Fix |
|---|---|
| 404 page | `index.html` is inside another folder. Move it to the top level, or re-upload following the note in step 4. |
| Site not there yet | Wait 2 minutes, then refresh. Check that step 5 says `main` and `/ (root)`. |
| Old version still showing | Hard refresh (Ctrl+Shift+R, or Cmd+Shift+R on Mac). |
| Upload fails on a big file | GitHub's browser upload accepts files up to 25 MB each. The slides are about 21 MB, so they fit. |
| Pictures missing | The pictures are built into `index.html`, so this should not happen. If it does, check that `assets` was uploaded too. |

## Small things you may want to change

- The **Code on GitHub** button points to `https://github.com/Royce-Gopaul/NLP_Project`. To point somewhere else, edit `index.html` and replace that link (use the browser's find: Ctrl+F or Cmd+F).
- The team names, process log and documents list are all plain text in `index.html`.

## Optional: upload with one command

If you are comfortable with a terminal, `extras/upload-to-github.sh` does the whole upload for you. It needs git and the GitHub CLI (https://cli.github.com), and it finds the `website` folder on its own.

```bash
cd music-website-package/extras

# new public repo with the site turned on:
./upload-to-github.sh own music-analysis

# or a pull request into Royce-Gopaul/NLP_Project (site goes in docs/):
./upload-to-github.sh pr
```
