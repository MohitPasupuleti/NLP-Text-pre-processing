# Movie Genre Classification Dataset

I built an NLP dataset from The Movie Database (TMDB) as a self-directed assignment in API data collection and text preprocessing. The resulting dataset contains one movie per row, a preprocessed movie description, and a single genre label for future multiclass classification.

## Results

| Stage | Movie records |
| --- | ---: |
| Retrieved from 500 API pages | 10,000 |
| Unique movie IDs after deduplication | 9,419 |
| Movies retained with exactly one genre | 1,308 |
| Final records after text preprocessing | 1,308 |

The final dataset contains **16 genres**, zero duplicate movie IDs, and zero empty cleaned descriptions. The row counts describe this run of the assignment. TMDB's results can change over time.

## Progress

- [x] Set up the Git repository and Python project.
- [x] Fetch and inspect movie and genre API responses.
- [x] Create a reusable request function and collect 500 pages.
- [x] Deduplicate movies, map genres, and assign one genre per movie.
- [x] Clean descriptions, tokenize words, and remove stop words.
- [x] Validate and export the classification dataset.

## Project structure

```text
NLP-Text-pre-processing/
├── README.md
├── .gitignore
├── requirements.txt
├── notebooks/
│   ├── 01_build_movie_dataset.ipynb
│   └── 02_text_preprocessing.ipynb
└── data/
    ├── raw/
    │   └── movies_single_genre.csv
    └── processed/
        └── movie_genre_classification.csv
```

The CSVs are generated locally by the notebooks. Git ignores the data folders, virtual environment, and credentials.

## Setup

Clone the repository and run these commands from its root on macOS or Linux.

```bash
git clone https://github.com/MohitPasupuleti/NLP-Text-pre-processing.git
cd NLP-Text-pre-processing
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords
mkdir -p data/raw data/processed
jupyter lab
```

Open the notebooks in sequence. The notebook prompts for a TMDB API key using Python's `getpass()`. Use your own key. [TMDB authentication guide](https://developer.themoviedb.org/docs/authentication-application)

The notebook paths assume Jupyter starts their kernels in the `notebooks/` directory. Check the current directory before reading or writing CSVs if necessary.

## 1. Data collection and preparation

The first notebook uses two TMDB endpoints.

| Endpoint | Data retrieved |
| --- | --- |
| `/3/movie/top_rated` | Paginated movie records with titles, descriptions, and genre IDs |
| `/3/genre/movie/list` | Mapping of genre IDs to genre names |

[Top-rated movie endpoint](https://developer.themoviedb.org/reference/movie-top-rated-list) · [Movie genre endpoint](https://developer.themoviedb.org/reference/genre-movie-list)

The notebook uses a reusable `fetch_data(endpoint, api_key, page=None)` function, a `requests.Session()`, and HTTP status checking. The pagination loop collects movie records in a list and caps the page number at 500, the API's supported maximum. [TMDB error reference](https://developer.themoviedb.org/docs/errors)

For a fresh run, the URL construction in the request function should accommodate endpoint arguments both with and without a leading slash.

```python
url = f"https://api.themoviedb.org/3/{endpoint.lstrip('/')}"
```

The accumulated list becomes a pandas DataFrame. After removing 581 duplicate movie IDs, the genre dictionary maps numeric IDs to readable names. The single-genre rule retains only movies whose genre list contains exactly one entry, leaving 1,308 records. The resulting single-genre dataset is saved to `data/raw/movies_single_genre.csv`.

## 2. Text preprocessing

The second notebook loads the raw CSV and builds reusable Python functions. It keeps the original descriptions alongside the cleaned versions.

| Transformation | Implementation |
| --- | --- |
| Lowercasing | Convert descriptions with `.str.lower()`. |
| HTML tag removal | Compile a regex matching simple HTML tags and substitute spaces. |
| URL removal | Compile a regex matching common HTTP, HTTPS, and www URLs. |
| Emoji removal | Use `emoji.replace_emoji()` with a space replacement. |
| Chat-word assessment | Screened descriptions for 37 common abbreviations. No genuine matches were found, so chat-word expansion was skipped. |
| Punctuation removal | Replace ASCII punctuation and characters in Unicode punctuation categories with spaces. |
| Word tokenization | Use NLTK's `word_tokenize(text, preserve_line=True)`. |
| Stop-word removal | Filter tokens against a set of English NLTK stop words, preserving `no`, `not`, and `nor`. |
| Text reconstruction | Join filtered tokens with single spaces. |

[NLTK tokenization documentation](https://www.nltk.org/api/nltk.tokenize.html)

For example, a fabricated description such as `<p>The hero is not alone! 🎬</p>` becomes `hero not alone` after the pipeline.

## 3. Validate and export

The second notebook checks the cleaned text and duplicate movie IDs and compares original and processed descriptions. The final CSV, `data/processed/movie_genre_classification.csv`, contains the following five columns.

| Column | Description |
| --- | --- |
| `id` | TMDB movie identifier |
| `title` | Movie title |
| `genre_names` | Single genre label (classification target) |
| `overview` | Original movie description |
| `description_clean` | Preprocessed text (classification input) |

## Dataset limitations

The single-genre filtering rule retained approximately 14% of the 9,419 unique movies. The classes are imbalanced.

| Genre | Movies |
| --- | ---: |
| Drama | 617 |
| Comedy | 456 |
| Horror | 136 |
| Thriller | 35 |
| Western | 32 |
| Action | 16 |
| Music | 4 |
| Science Fiction | 4 |
| History, Mystery, Adventure, Family, Crime, War, Fantasy, Animation | 1 each |

The dataset is suitable for practicing preprocessing. The rare classes will require additional examples or a revised class selection when training and evaluating a classifier. Removing punctuation and stop words may also remove information from contractions.

## Credits

This assignment uses movie data from TMDB. [The Movie Database](https://www.themoviedb.org/)

This product uses the TMDB API but is not endorsed or certified by TMDB. [TMDB attribution guidelines](https://developer.themoviedb.org/docs/faq)
