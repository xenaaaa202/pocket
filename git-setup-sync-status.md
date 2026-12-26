# Git Setup & Sync Status

This file documents the local Git and GitHub configuration for this repository so tools like OpenCode know the exact state and can safely commit and push changes.

## Repository Details

* **Local Directory:** `/home/xive/Projects/pocket`
* **Remote (`origin`):** `git@github.com:xenaaaa202/pocket.git` (private repo)
* **GitHub Account:** `xenaaaa202`
* **Git User Name:** `xenaaaa202`
* **Git User Email:** `243047364+xenaaaa202@users.noreply.github.com` (GitHub noreply; the previous Gmail address is rejected on push by GitHub email privacy protection)
* **Pager:** `core.pager=cat` (configured because `less` is not installed)

## Authentication

* **Method:** SSH (`~/.ssh/id_ed25519` / `~/.ssh/id_ed25519.pub`)
* **Status:** Verified and authenticated via `ssh -T git@github.com` (`Hi xenaaaa202! You've successfully authenticated`).
* **Note:** If a new terminal session doesn't have the key loaded, run:

  ```bash
  eval "$(ssh-agent -s)"
  ssh-add ~/.ssh/id_ed25519
  ```

## Current State

* Local folder is initialized as a Git repository.
* Remote `origin` is linked to `git@github.com:xenaaaa202/pocket.git`.
* Ready for staging, committing, and pushing to `main`:

  ```bash
  git branch -M main
  git add .
  git commit -m "Initial sync"
  git push -u origin main
  ```
* If the initial push is rejected because the remote already has commits (e.g., a `README`):

  ```bash
  git pull origin main --allow-unrelated-histories
  git push -u origin main
  ```

## Everyday Sync Workflow

```bash
git status
git add .
git commit -m "Describe changes"
git push
```

(Run `git pull` first if changes were made directly on GitHub.)