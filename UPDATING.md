# Updating the site

You can make every change below on github.com: open the file, click the pencil, edit, and commit to `master`. The live site updates about two minutes later. In the `data/` files, copy an existing entry and keep its spacing.

| To change | Edit |
|---|---|
| Biography | `content/_index.md` |
| Title, tagline, email, research interests | `hugo.yaml`, under `params` |
| Papers | `data/papers.yaml` |
| Talks and posters | `data/talks.yaml` |
| Software and projects | `data/projects.yaml` |
| Expository writing | `data/writing.yaml` |
| Teaching | `data/teaching.yaml` |
| Experience, education, awards | `data/experience.yaml`, `data/education.yaml`, `data/awards.yaml` |
| News | `data/news.yaml` (newest first) |
| Photo | replace `static/images/photo.jpg`, keeping the same name |

## Add a paper

Upload the PDF to `static/files/`, then add an entry to `data/papers.yaml`:

```yaml
- title: "Paper title"
  authors: ["John P. Gallagher", "Coauthor Name"]
  year: "2027"
  date: "2027-03"
  status: "working paper"
  venue: ""
  details: ""
  link: ""
  pdf: "files/paper-title.pdf"
  abstract: "One paragraph."
```

`status` can be `work in progress`, `working paper`, `under review`, `revise and resubmit`, `accepted`, or `published`. When a paper is published, change `status` and fill in `venue`, `details`, and `link`. Entries appear under "Ongoing Research"; add `past: true` to list one under "Past Research" instead.

## Add your CV

Upload the PDF as `static/files/cv.pdf`. Then in `hugo.yaml`, remove the first `#` from the `cv:` line and from the `CV` line in the menu. The link appears in the menu and under your biography.

## Link a project

In `data/projects.yaml`, add a line under that project's `links`, for example `- { name: "GitHub", url: "https://github.com/jpgallagher1/HMC-Research" }`.

## Link a course paper

In `data/writing.yaml`, add a `link` line to that entry with a web address, such as a Colab notebook. For a PDF, upload it to `static/files/` and put its path in that entry's `pdf` field, for example `pdf: "files/symplectic-integrators.pdf"`.

If the work builds on someone else's, add a `credit` line, for example `credit: "Adapted from a notebook by Winnie Xu."`. It appears under the course. Projects can have a `credit` line too.

## Change the look

Colours, type sizes, and spacing are in `assets/css/style.css`; the colours are the `--color-` lines near the top. The order of the sections is the order they appear in `layouts/index.html`.

## Change the background art

Four drawings sit behind the page: the phase portrait (biography), four peaks (Talks), Neal's funnel (Teaching), and Lotka-Volterra (Experience). In `layouts/index.html`, each is a `{{ template "bg" ... }}` at the start of its section: move it to another section, change `right` to `left`, or delete it. Size, position, and strength (`--bg-opacity`) are the `.bg-` lines in `assets/css/style.css`.

## Redraw the trajectory graphics

The background drawings and `static/images/banana.svg` (on the JAX project card) are drawn by `tools/trajectories.py`, which samples them with the integrators in `HMC-Research`:

```bash
python tools/trajectories.py /path/to/HMC-Research/CHMC
```
