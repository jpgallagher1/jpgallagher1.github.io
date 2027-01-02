# Updating the site

You can make every change below on github.com: open the file, click the pencil, edit, and commit to `master`. The live site updates about two minutes later. In the `data/` files, copy an existing entry and keep its spacing.

| To change | Edit |
|---|---|
| Biography | `content/_index.md` |
| Title, opening sentence, email, profile links, teaching summary, personal note | `hugo.yaml`, under `params` |
| Current research and publications | `data/papers.yaml` |
| Software and projects | `data/projects.yaml` |
| Writing page | `data/writing.yaml` |
| Talks and posters | `data/talks.yaml` |
| Photo | replace `static/images/photo.jpg`, keeping the same name |

Course-by-course teaching, education, employment, service, and awards are in the CV rather than on the page.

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

`status` can be `ongoing research`, `working paper`, `under review`, `revise and resubmit`, `accepted`, or `published`. Accepted and published papers appear under "Publications"; everything else appears above them as current research, where it can also have a `summary`, `questions`, `background`, and `links`. When a paper is published, change `status` and fill in `year`, `venue`, `details`, and `link`.

## Replace your CV

Upload the new PDF to `static/files/` with its date in the name, then change the `cv:` line in `hugo.yaml`. The menu, the biography, and the Teaching section all use that line. Everything in `static/` is public, so take your phone number out of the PDF first.

## Add Google Scholar, LinkedIn, or an internship note

In `hugo.yaml`, remove the first `#` from the `scholar:`, `linkedin:`, or `seeking:` line and check the text after it.

## Add slides or a poster

Upload the PDF to `static/files/`, then add a `slides:` or `poster:` line to that entry in `data/talks.yaml`, for example `slides: "files/2026-siam-ncc-slides.pdf"`.

## Link a project

In `data/projects.yaml`, add a line under that project's `links`, for example `- { name: "GitHub", url: "https://github.com/jpgallagher1/HMC-Research" }`.

## Link a course report

In `data/writing.yaml`, upload the PDF to `static/files/` and put its path in that entry's `pdf` field, for example `pdf: "files/symplectic-integrators.pdf"`. For something online, such as a Colab notebook, add a `link` line instead. `featured: true` lists an entry under "Selected course reports"; the rest go under "Archive".

If the work builds on someone else's, add a `credit` line, for example `credit: "Adapted from a notebook by Winnie Xu."`. It appears under the course. Projects can have a `credit` line too.

## Change the look

Colours, type sizes, and spacing are in `assets/css/style.css`; the colours are the `--color-` lines near the top. The order of the sections is the order they appear in `layouts/index.html`.

## Change the background art

Four drawings sit behind the pages: the phase portrait (biography), Lotka-Volterra (Research), four peaks (Talks), and Neal's funnel (Writing page). Each is a `{{ partial "bg.html" "name" }}` at the start of its section in `layouts/index.html` or `layouts/_default/writing.html`: move it to another section or delete it. They fade out behind the text by themselves. Size, position, and strength (`--bg-opacity`) are the `.bg-` lines in `assets/css/style.css`.

## Redraw the trajectory graphics

The background drawings and `static/images/banana.svg` (on the JAX project card) are drawn by `tools/trajectories.py`, which samples them with the integrators in `HMC-Research`:

```bash
python tools/trajectories.py /path/to/HMC-Research/CHMC
```

The hare and lynx chart is drawn by `tools/predator_prey.py` from the samples saved with the PHYS 281 project:

```bash
python tools/predator_prey.py "/path/to/Phys 281/final_proj/scripts"
```
