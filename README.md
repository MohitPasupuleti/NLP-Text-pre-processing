# Movie Genre Classification Dataset

I’m building an NLP dataset from The Movie Database (TMDB). I’ll collect top-rated movies page by page, turn the API responses into a pandas DataFrame, and clean each movie’s description. The final dataset will have one row per movie, a cleaned description as the input, and one genre as the target.

## Progress

- [x] Document the assignment, data source, and implementation plan.
- [ ] Fetch and inspect the first movie page and the genre list.
- [ ] Collect multiple pages and save the raw DataFrame.
- [ ] Apply the single-genre labeling rule and clean the descriptions.
- [ ] Validate and export the classification dataset.

## 1. Clone the GitHub repository

Run this from the `NLP_CampusX` folder that currently contains this README. It creates a sibling checkout and copies the README into its root. If `cp -i` prompts you about an existing README, review that file before deciding whether to replace it.

```bash
cd ..
git clone https://github.com/MohitPasupuleti/NLP-Text-pre-processing.git
cd NLP-Text-pre-processing
cp -i ../NLP_CampusX/README.md README.md
git remote -v
git status --short --branch
```

`git clone` sets up the `origin` remote for the existing GitHub repository. If you already have a checkout, open it and copy this README into its root. [GitHub cloning guide](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository)

## 2. Create the project files

Build this structure inside the checkout as you work through the assignment.

```text
NLP-Text-pre-processing/
├── README.md
├── .gitignore
├── requirements.txt
├── notebooks/
│   └── 01_build_movie_dataset.ipynb
└── data/
    ├── raw/
    │   └── movies_raw.csv
    └── processed/
        └── movies_genre_classification.csv
```

- In `requirements.txt`, list `requests`, `pandas`, `nltk`, `emoji`, and `jupyterlab`, one per line.
- In `.gitignore`, add `.venv/`, `.env`, `.ipynb_checkpoints/`, `__pycache__/`, `/data/raw/`, and `/data/processed/`, one per line. The notebook will generate the CSVs locally.
- Create `notebooks/01_build_movie_dataset.ipynb` in JupyterLab. Give it sections for the first request, pagination, labeling, preprocessing, and validation.

After creating `.gitignore` and `requirements.txt`, run these commands from the checkout root on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords punkt_tab
mkdir -p notebooks data/raw data/processed
```

## 3. Make your first API request

The top-rated endpoint returns movie records under `results`. Each record includes `id`, `title`, `overview`, and `genre_ids`. The genre endpoint returns a `genres` list that maps IDs to names. [Top-rated endpoint](https://developer.themoviedb.org/reference/movie-top-rated-list) · [Movie genre endpoint](https://developer.themoviedb.org/reference/genre-movie-list)

Replace the key shared in the assignment and enter the replacement at the prompt below. This macOS `zsh` command reads it without echoing it or putting its value in shell history. Start JupyterLab from the same terminal so the notebook can read `TMDB_API_KEY`. [TMDB API authentication](https://developer.themoviedb.org/docs/authentication-application)

```zsh
read -rs 'TMDB_API_KEY?TMDB API key: '
export TMDB_API_KEY
```

Try page 1 from the terminal first. `--get` sends an HTTP GET, and `--data-urlencode` adds query parameters to the URL. The response body is JSON.

```bash
curl --fail --silent --show-error --get \
  'https://api.themoviedb.org/3/movie/top_rated' \
  --data-urlencode "api_key=${TMDB_API_KEY}" \
  --data-urlencode 'language=en-US' \
  --data-urlencode 'page=1'

jupyter lab
```

In the notebook, use `requests` to make the same request. Passing a `params` dictionary lets `requests` encode the parameters. Check the HTTP status before reading the JSON. The error message below reports the status without exposing the URL, which contains the key.

```python
import os

import requests


def get_tmdb(path, **query):
    params = {
        "api_key": os.environ["TMDB_API_KEY"],
        "language": "en-US",
        **query,
    }
    try:
        response = requests.get(
            f"https://api.themoviedb.org/3/{path}", params=params, timeout=20
        )
    except requests.RequestException:
        raise RuntimeError(f"TMDB request failed for {path}") from None
    if response.status_code != 200:
        raise RuntimeError(f"TMDB returned HTTP {response.status_code} for {path}")
    return response.json()


first_page = get_tmdb("movie/top_rated", page=1)
genre_response = get_tmdb("genre/movie/list")
genre_names = {item["id"]: item["name"] for item in genre_response["genres"]}

print(first_page["page"], first_page["total_pages"])
print(len(first_page["results"]))
```

## 4. Collect pages and build the DataFrame

1. Start with three pages while developing. Calculate the last page as `min(requested_pages, first_page["total_pages"], 500)`. TMDB page numbers start at 1 and go up to 500. [TMDB error reference](https://developer.themoviedb.org/docs/errors)
2. Start with `rows = list(first_page["results"])`. Loop over `range(2, last_page + 1)` and extend `rows` with each response’s `results`. Print each page number and result count so you can see what was collected. A failed request should stop collection before you export the data.
3. Use `pd.DataFrame.from_records(rows)` after importing `pandas as pd`. Keep `id`, `title`, `overview`, and `genre_ids`. Rename `id` to `movie_id` and `overview` to `description`, then deduplicate on `movie_id`.
4. Inspect `df.head()` and save `movies_raw.csv` with `index=False`. Continue from the in-memory DataFrame for the next step, where `genre_ids` is still a list.

In a notebook under `notebooks/`, `Path("../data")` points to the data directory when the kernel starts in the notebook folder. Check `Path.cwd()` after `from pathlib import Path` to confirm before saving.

## 5. Define the classification target

TMDB can assign several genres to one movie. For this assignment, **keep movies with exactly one genre ID that appears in the genre lookup**. A movie tagged only `Drama` gets the label `Drama`. A movie tagged both `Drama` and `Comedy` is excluded. This gives each movie exactly one target for multiclass classification. Report how many movies the rule excludes because it changes which movies are represented.

Use `genre_names` to turn each retained ID into a string label called `genre`. Keep the raw `description` for comparison and add a separate `description_clean` column. The final CSV will contain `movie_id`, `title`, `description`, `description_clean`, and `genre`. For a future model, use `description_clean` as the feature and `genre` as the target. The title and ID help identify records.

## 6. Clean the description column

Build a `clean_description(text)` function one step at a time. Print the result after each step on a made-up example before applying the function with `df["description"].map(clean_description)`.

| Step | How to apply it |
| --- | --- |
| 1. Handle missing values and lowercase | Return an empty string for a missing description. Use `html.unescape` to decode entities such as `&amp;`, then call `.lower()`. |
| 2. Remove HTML tags | Use `re.sub(r"</?[a-z][^>]*>", " ", text)` for simple tags such as `<p>` and `</p>`. The replacement space keeps adjacent words separate. |
| 3. Remove URLs | Use the regular expression below to replace `http://`, `https://`, and `www.` URLs with a space before punctuation cleanup. |
| 4. Remove emojis | Use `emoji.replace_emoji(text, replace=" ")`. Try an emoji next to a word to check that the remaining words stay separate. |
| 5. Expand chat words | Define a small dictionary such as `{"brb": "be right back", "idk": "i do not know", "u": "you"}`. Use `re.sub` with `r"\b\w+\b"` and look up each match so `u` stays untouched inside words such as `run`. |
| 6. Remove punctuation | Use `unicodedata.category(char).startswith("P")` to identify punctuation. Replace punctuation with spaces and join the characters back together. |
| 7. Tokenize into words | Use NLTK’s `word_tokenize(text, preserve_line=True)` to turn the cleaned text into a list of word tokens. |
| 8. Remove stop words and rejoin | Build a set from `stopwords.words("english")` once outside the function. Keep `no`, `not`, and `nor` by subtracting them from that set. Filter the tokens, then use `" ".join(tokens)` to make the final string. |

The URL substitution in Python is `re.sub(r"(?:https?://|www\.)\S+", " ", text)`. It also consumes punctuation immediately attached to a URL. For a sentence-tokenization experiment, try `sent_tokenize` on a version that preserves sentence-ending punctuation. The word-tokenization path above treats the entire description as one text. [NLTK tokenization documentation](https://www.nltk.org/api/nltk.tokenize.html)

For example, `<p>BRB, the HERO is not alone! 🎬</p> https://example.com` should become `right back hero not alone`. The expansion turns `BRB` into `be right back`, then stop-word filtering removes `be`, `the`, and `is`.

## 7. Validate and export

- Record the number of rows fetched, unique movies, movies retained by the genre rule, and rows left after dropping empty cleaned descriptions.
- Check that `movie_id` is unique, every row has one genre, and `genre.value_counts()` has at least two classes. Review the counts for rare genres.
- Print a few raw and cleaned descriptions side by side. Include examples with tags, URLs, punctuation, chat words, stop words, and emojis to check each rule.
- Save the final DataFrame to `data/processed/movies_genre_classification.csv` with `index=False`. Read the CSV back and verify that it has the five expected columns and the same row count. Update the progress checklist as you finish each step.

## 8. Commit and push

From the checkout root, review the README and commit it. If the clone was empty and your current branch has a different name, run `git branch -m main` after the commit and before the push to publish it as `main`.

```bash
git add README.md
git diff --cached -- README.md
git commit -m "Document movie genre classification assignment"
git push -u origin HEAD
```

When you finish writing the other files, stage them explicitly with `git add .gitignore requirements.txt notebooks/01_build_movie_dataset.ipynb`. Check staged changes and notebook outputs for credentials before committing, then run `git push`.

## Credits

This assignment uses movie data from TMDB. [The Movie Database](https://www.themoviedb.org/)

This product uses the TMDB API but is not endorsed or certified by TMDB. [TMDB attribution guidelines](https://developer.themoviedb.org/docs/faq)
