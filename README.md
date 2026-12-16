# Agentic CSV Processing

An experimental agent for preprocessing a CSV file from a natural-language request. The goal is to let the agent inspect data, choose appropriate transformations, execute them, and evaluate the result before deciding what to do next.

The application is designed around a local CLI and local processing tools, with an LLM API providing decisions. Registered pandas, scikit-learn, and NLTK transformations supply common operations; generated Python code supplies custom processing when needed.

**Development status:** the repository currently implements a plan, code-generation, execution, and evaluation loop. The tool-driven action loop described below is the target architecture. The transformation registry is still being developed and is not connected to the orchestrator.


## Requirements

- Python 3.11.4 or later, subject to dependency compatibility.
- [uv](https://docs.astral.sh/uv/) for dependency management.
- Docker with a running daemon for generated-script execution.
- An OpenAI API key and access to the model you configure.

## Setup

Run these commands from the repository root:

```sh
uv sync --extra dev
docker build -t csv-agent:latest .
mkdir -p output
```

The image tag must be `csv-agent:latest`, matching the current orchestrator. The Dockerfile installs pandas; rebuild the image after changing its dependencies.

### NLTK resources

For stopword removal and WordNet lemmatization in the local transformation modules, download the corpora into the project:

```sh
uv run python -m nltk.downloader -d ./nltk_data stopwords wordnet
export NLTK_DATA="$PWD/nltk_data"
```

`uv sync` installs NLTK itself; the downloader command installs its resource files. `TreebankWordTokenizer` and the default `SnowballStemmer` do not require additional downloads.

To distribute these resources, include the `nltk_data` directory with the application and set `NLTK_DATA` to its location. The current Docker image does not include NLTK or these corpora, and `.dockerignore` excludes files other than the Dockerfile. Bundling them in the sandbox requires updating both files. Download resources during setup or image construction: the execution container has networking disabled.

## Configuration and CLI

Inspect the available arguments:

```sh
uv run python src/main.py --help
```

Create a local INI file, for example `.config`:

```ini
[config]
api_key = YOUR_OPENAI_API_KEY
model = YOUR_MODEL_ID
```

Use a CSV path and a quoted preprocessing request as the positional arguments:

```sh
uv run python src/main.py dataset/input.csv \
  "Fill missing age values with the median and one-hot encode country" \
  --config .config \
  --output output/cleaned.csv
```

Alternatively, use an environment variable for the API key and pass the model explicitly:

```sh
export OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
uv run python src/main.py dataset/input.csv \
  "Remove duplicate rows" \
  --model YOUR_MODEL_ID \
  --output output/cleaned.csv
```

These commands describe the existing CLI interface. The target action loop is not yet available, and full pipeline execution still requires the integration fixes listed below.

| Argument | Purpose |
| --- | --- |
| `input_path` | Path to a CSV file. Directory processing is not implemented. |
| `user_request` | Natural-language preprocessing instructions. |
| `-o`, `--output` | Base output path; defaults to `./output/output.csv`, producing `output_train.csv` and `output_test.csv`. Parent directories are created automatically. |
| `--label` | Required target column, preserved separately during feature preprocessing. Replace `target` in the examples with your column name. |
| `--test-size` | Fraction reserved for testing; defaults to `0.2`. |
| `--random-state` | Reproducible train/test split seed; defaults to `42`. |
| `--config` | Read the API key and model from a specified INI file. |
| `--api-key` | Supply the API key directly. |
| `--model` | Supply the model identifier directly. |
| `-v`, `--verbose` | Enable debug logging. |

`--config` cannot be combined with `--api-key` or `--model`. Without `--config`, the API-key lookup order is the argument, the default config file, then `OPENAI_API_KEY`. The model comes from `--model` or the default config file; the CLI has no fallback model.

The default config location is determined by `platformdirs.user_config_path("single-file-agentic-processing") / "config.ini"`. A repository-local `.config` must be selected explicitly with `--config`.

## Preprocessing operations

The planner currently recognizes these operation names. Recognition does not mean the corresponding registry implementation is complete.

| Category | Operations |
| --- | --- |
| Cleaning | `imputation`, `outlier_handling`, `deduplication` |
| Numerical | `standardization`, `min_max_scaling`, `binning` |
| Encoding | `one_hot_encoding`, `ordinal_encoding`, `target_encoding` |
| Feature selection and reduction | `feature_selection`, `pca` |
| Text | `text_lowercase`, `text_tokenization`, `stopword_removal`, `stemming`, `lemmatization` |

The current planner represents column operations as objects containing `column`, `type`, `parameters`, and `output_columns`. Dataset-level operations are placed in a separate `dataset_operations` list. Column operations are listed in execution order.

The transformation modules are being developed independently of the generated-script path. Their signatures, operation fields, and mutation behavior are still being aligned. Numerical and cleaning operations are largely placeholders; categorical and text implementations are partial.

## Implementation priorities

1. Fix existing integration mismatches: the orchestrator passes a positional LLM client to the keyword-only `MetadataExtractor` constructor and into the evaluator's threshold argument.
2. Align operation fields (`column` versus `column_name`) and complete the transformation interface. The intended in-place contract returns `None`; current signatures and implementations still vary.
3. Connect validated action dispatch to inspection tools, registered transformations, and the existing generated-code sandbox.
4. Feed tool observations back to the model and support clarification, evaluation, completion, and bounded stopping.
5. Complete operation-specific checks and train/test state handling. The current evaluator does not verify every planner operation.
6. Bundle any dependencies and NLP resources required inside the sandbox. Its current image provides pandas only.

## Project layout

```text
src/
  main.py                  CLI and configuration
  orchestrator.py          Generation, execution, and revision loop
  metadata_extraction.py   Dataset profiling
  planner.py               Plan generation and diagnosis
  llm_runner.py            LLM client wrapper
  prompts.py               Planner and code-generation prompts
  evaluator.py             Output evaluation
  evaluator_utils/         Integrity checks and structured results
  transformations/         Cleaning, encoding, numerical, and text operations
tests/                     Development tests
nltk_data/                 Downloaded NLP resources
Dockerfile                 Generated-script execution environment
```
