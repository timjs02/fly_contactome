---
layout: default
title: GitHub Pages publishing
permalink: /publishing.html
---

# GitHub Pages publishing

This `docs/` directory is a self-contained Jekyll site. It has an `index.md` homepage, a `_config.yml` file selecting the Cayman theme, and Markdown pages linked with their rendered `.html` names.

## Publish from a repository branch

The simplest setup is GitHub's **Deploy from a branch** option; no additional repository workflow is required.

1. Commit this `docs/` directory to the branch you want to publish. For the repository's default site, use `main` after the documentation changes are merged there.
2. Open the repository on GitHub and go to **Settings → Pages**.
3. Under **Build and deployment**, choose **Deploy from a branch**.
4. Under **Branch**, select `main` (or another intended branch).
5. Under **Folder**, select **/docs** (the documentation folder at the repository root).
6. Save the setting. GitHub builds and publishes the site, normally at `https://timjs02.github.io/fly_contactome/` for this repository.

If your repository uses a different GitHub Pages source setting, keep the important requirement: the published source root must contain `index.md` and `_config.yml` together. Do not select the repository root while leaving the site configured to expect these files in `docs/`.

## Why this layout works

| File or setting | Purpose |
| --- | --- |
| `docs/index.md` | Homepage and documentation navigation. |
| `docs/_config.yml` | Jekyll title, description, Markdown parser, and Cayman theme. |
| `docs/workflows.md` | Rendered architecture and workflow page. |
| `docs/api-reference.md` | Rendered technical API reference. |
| `docs/guides.md` | Rendered analysis guides and notebook catalog. |
| `docs/tutorials.md` | Rendered step-by-step tutorials. |
| Links such as `api-reference.html` | Match the HTML files produced by Jekyll from the Markdown pages. |

Do not add `.nojekyll` to this directory if you want GitHub to render the Markdown through Jekyll. The site does not need a custom GitHub Actions workflow for branch-folder publishing.

## Source and asset links

Links to notebooks and source files use absolute GitHub URLs, for example:

```text
https://github.com/timjs02/fly_contactome/blob/main/scripts/analysis/roi_concave_hull.ipynb
```

This avoids broken `../scripts/...` links when only `docs/` is published. If the repository is renamed or forked, update those URLs to the new repository location. Links between documentation pages remain relative and work on the generated site.

The documentation does not copy meshes, result CSVs, ROI pickles, HTML visualizations, credentials, or other generated data into the site. Keep those artifacts in their configured result locations.

## Pre-publish checklist

- [ ] `docs/index.md` exists and links to every documentation section.
- [ ] Every documentation-page link uses the rendered `.html` filename.
- [ ] Source links point to the intended repository and branch.
- [ ] No token, password, pairing code, or other credential is present in the documentation.
- [ ] Commands use the current `src/runner.py` options; older notebook commands are labeled as exploratory where necessary.
- [ ] The branch selected in **Settings → Pages** contains the complete `docs/` directory.
- [ ] After saving the Pages setting, open the published URL and check the homepage and one linked page.

## Local validation

GitHub Pages supplies the Jekyll build environment. A plain static file server is not a substitute for checking the rendered site because it does not convert Markdown to HTML. After publishing, verify:

1. The homepage loads.
2. The API reference, guides, tutorials, workflows, and publishing pages are reachable from the homepage.
3. Code blocks and tables render correctly.
4. GitHub source links open the intended files.
5. No generated result or credential file was accidentally included in `docs/`.

## Scope of this documentation change

The documentation files and Jekyll configuration are contained in `docs/`. Root-level repository settings, workflows, and source code are not changed by this documentation task. If the repository later requires an Actions-based Pages deployment instead of branch-folder publishing, that is a separate root-level configuration change.
