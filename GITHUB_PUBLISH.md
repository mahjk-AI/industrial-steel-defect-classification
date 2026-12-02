# Publish this project to GitHub

1. Unzip the package and open a terminal **inside** the folder
   `industrial-steel-defect-classification`.
2. Create an **empty** repository on GitHub named
   `industrial-steel-defect-classification` (do not auto-add a README).
3. Run these commands, replacing `YOUR_USERNAME` with your GitHub username:

```bash
git init
git add .
git commit -m "Publish PyTorch industrial defect classification project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/industrial-steel-defect-classification.git
git push -u origin main
```

You can alternatively open the extracted folder with **GitHub Desktop**,
commit, and publish the repository.

## Important checks before making it public

- **Do not upload raw dataset files** until you have checked distribution rights.
  The `.gitignore` excludes `data/` by default.
- The supplied `best_resnet18.pth` checkpoint is about **44.8 MB**.
  It's below GitHub's 100 MB Git hard limit, but above GitHub's **25 MB**
  browser-upload limit. Use **Git / GitHub Desktop** rather than dragging
  the model file into the browser uploader. Git history may grow with model
  revisions; consider Git LFS or GitHub Releases if you will update it often.
- Add the exact dataset download source to `DATASET.md` after verifying it.
- Choose and add a code license yourself after reviewing applicable rights.
- Review `MODEL_CARD.md` before making generalization claims in the README.

For a first upload, the clean notebook, README, CLI, and weights are already
included and ready for Git.
