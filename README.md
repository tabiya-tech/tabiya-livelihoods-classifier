# Tabiya Livelihoods Classifier

The Tabiya Livelihoods Classifier provides an easy-to-use implementation of the entity-linking paradigm to support job description heuristics. Using state-of-the-art transformer neural networks, this tool can extract five entity types: Occupation, Skill, Qualification, Experience, and Domain. For the Occupations and Skills, ESCO-related entries are retrieved. The procedure consists of two discrete steps: entity extraction and similarity vector search.

## Architecture

See [ARCHITECTURE.md](./ARCHITECTURE.md) for a full overview of the system design, services, and infrastructure.

## Related Repositories

The classifier is a standalone tool. [Compass Connect](https://github.com/tabiya-tech/compass-connect), Tabiya's open-source career guidance
platform, is one of the applications that can use it: Compass Connect can link the skills from a conversation through
the classifier's API (`BACKEND_SKILL_LINKER=classifier` in the Compass Connect configuration). The Compass Connect
README lists the other Tabiya tools it uses.

## Deployed Environments

Environments follow the pattern `<env>.classifier.tabiya.tech`. The `dev` environment is used as an example below.

| Resource | URL |
|----------|-----|
| API | `https://dev.classifier.tabiya.tech` |
| App (dashboard) | `https://app.dev.classifier.tabiya.tech` |
| Docs | `https://docs.dev.classifier.tabiya.tech` |
| API health check | `https://dev.classifier.tabiya.tech/v1/health` |
| Classify Swagger UI | `https://dev.classifier.tabiya.tech/docs` |
| NER Swagger UI | `https://dev.classifier.tabiya.tech/docs/ner` |
| NEL Swagger UI | `https://dev.classifier.tabiya.tech/docs/nel` |

## Table of Contents

- **[Installation](#installation)**
- **[Use the model](inference/README.md)**: Instructions on how to use the inference pipeline.
- **[Job Analysis Application](app/README.md)**: A web application for analyzing job descriptions and extracting and linking relevant entities.
- **[Training](train/README.md)**: Details on how to train the model.
- **[Model's Architecture](#models-architecture)**
- **[Languages](#languages)**
- **[Datasets](#datasets)**
- **[Contributing](#contributing)**
- **[License](#license)**
- **[Bibliography](#bibliography)**

## Installation

### Prerequisites

- A recent version of [git](https://git-scm.com/) (e.g. ^2.37 )
- [Python 3.10, 3.11 or 3.12](https://www.python.org/downloads/) (CI uses 3.11. 3.13 is not supported yet because `backend/nel` pins numpy 1.26.4, which has no Python 3.13 wheels)
- [Poetry 1.8 or higher](https://python-poetry.org/)
  > Note: to install Poetry consult the [Poetry documentation](https://python-poetry.org/docs/#installing-with-the-official-installer) 
  
  > Note: Install poetry system-wide (not in a virtualenv).
- [Git LFS](https://git-lfs.github.com/)

### Using Git LFS

This repository uses Git LFS for handling large files. Before you can use this repository, you need to install and set up Git LFS on your local machine.
See https://git-lfs.com/ for installation instructions.

After Git LFS is set up, follow these steps to clone the repository:

```shell
git clone https://github.com/tabiya-tech/tabiya-livelihoods-classifier.git
```

If you already cloned the repository without Git LFS, run:

```shell
git lfs pull
```

### Secret Scanning

A pre-commit hook scans the staged changes with **[gitleaks](https://github.com/gitleaks/gitleaks)** and aborts the
commit when it finds a secret, e.g. an API key or a cloud credential. Enable it once per clone:

1. Install gitleaks 8.25.0 or later, e.g. `brew install gitleaks`, see [installing](https://github.com/gitleaks/gitleaks#installing).
2. Point git to the hooks of the repository, at the project's root directory:
   ```bash
   git config core.hooksPath .githooks
   ```

The hooks directory also holds the Git LFS hooks (pre-push, post-checkout, post-commit, post-merge), since
`core.hooksPath` replaces the hooks that `git lfs install` put in `.git/hooks`.

The rules are configured in [.gitleaks.toml](.gitleaks.toml). A false positive is silenced there, or by adding its
fingerprint to [.gitleaksignore](.gitleaksignore). Never bypass the hook with `--no-verify` to commit a real secret: a
secret that was committed must be rotated, even if the commit is removed later.

To scan the whole history of the repository, run `gitleaks git` at the project's root directory.

### Install the dependencies

The repository is a monorepo of independent Poetry projects ("modules"). Each module has its own `pyproject.toml`,
its own `poetry.lock` and its own virtual environment:

| Directory | Poetry project | Notes |
|---|---|---|
| `backend/shared/` | `tabiya-shared` | Library used by the services, which install it in editable mode |
| `backend/ner/` | `tabiya-ner` | |
| `backend/nel/` | `tabiya-nel` | |
| `backend/nel_v2/` | `tabiya-nel-v2` | Needs the `inference` extra to run models locally |
| `backend/classify/` | `tabiya-classify` | |
| `backend/classify_v2/` | `tabiya-classify-v2` | |
| `training/` | `tabiya-training` | |
| `evaluation/` | `tabiya-evaluation` | |

The modules pin different versions of the same dependencies so they cannot share one virtual environment.

#### Before you start

Important: make sure you have deactivated any active virtual environment (`deactivate`) and any conda environment other than `base` (`conda deactivate`) before you run Poetry. Otherwise it will remove most packages from that other environment.

To point your IDE towards each module's environment, you'll need to know where they are. By default Poetry keeps them in a cache (run `poetry env info -p` to see where), but often it's easier to keep a `.venv` within each module's directory. This can be configured with a global Poetry setting:

```shell
poetry config virtualenvs.in-project true
```

#### Install one module

Run Poetry from inside the module's directory. `poetry env use` picks the Python version for the environment.

If using Poetry 2.x:

```shell
cd backend/ner
poetry env use python3.12
# Install from the lock file and remove packages the lock file does not list
poetry sync
```

If using Poetry 1.x:

```shell
cd backend/ner
poetry env use python3.12
# Install from the lock file and remove packages the lock file does not list
poetry install --sync
```

Both commands install the module's main and `dev` dependencies. `backend/nel_v2` needs its `inference` extra to load models locally: add `--extras inference`.

If Poetry reports that `pyproject.toml` changed significantly since `poetry.lock` was last generated, refresh the lock file without upgrading the locked versions, then install again:

```shell
# Poetry 2.x (keeping locked versions is the default)
poetry lock

# Poetry 1.x
poetry lock --no-update
```

#### Install every module

If using Poetry 2.x:

```shell
for d in backend/shared backend/ner backend/nel backend/nel_v2 backend/classify backend/classify_v2 training evaluation; do
  (cd "$d" && poetry env use python3.12 && poetry sync --all-extras)
done
```

If using Poetry 1.x:

```shell
for d in backend/shared backend/ner backend/nel backend/nel_v2 backend/classify backend/classify_v2 training evaluation; do
  (cd "$d" && poetry env use python3.12 && poetry install --sync --all-extras)
done
```

#### Use a module's environment

You have two options. The first is to run commands with `poetry run` from the module's directory:

```shell
cd backend/ner
poetry run pytest
```

The second is to activate the environment for your shell:

```shell
# Poetry 2.x (`poetry shell` moved to the poetry-plugin-shell plugin)
eval "$(poetry env activate)"

# Poetry 1.x
poetry shell
```

After which you can run `python` or `pytest`. If you choose to run by activating the env, remember to `deactivate` (or `exit` for `poetry shell`) before you run Poetry in a different module.

#### NLTK data

The NER service downloads the NLTK sentence tokenizer data (`punkt` and `punkt_tab`) when it first loads a model. To use
the tokenizer outside the service, download the data once:

```shell
cd backend/ner
poetry run python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

### Environment Variable & Configuration

The repo uses the following environment variable:

- `HF_TOKEN`: To use the project, you need access to the HuggingFace 🤗 entity extraction model. Contact the administrators via [hi@tabiya.org]. From there, you need to create a read access token to use the model. Find or create your read access token [here](https://huggingface.co/settings/tokens).
The backend supports the use of a `.env` file to set the environment variable. Create a `.env` file in the root
directory of the backend project and set the environment variables as follows:

```dotenv
# .env file
HF_TOKEN=<YOUR_HF_TOKEN>
```

> ATTENTION: The .env file should be kept secure and not shared with others as it contains sensitive information.
> It should not be committed to the repository.

- **[Use the model](inference/README.md)**: Instructions on how to use the inference tool.
- **[Use the API](app/README.md)**: Instructions on how to use the API.
- **[Training](train/README.md)**: Details on how to train the model.

## Model's Architecture

![Model Architecture](./pics/entity_linker.png)

## Languages

Every service image serves **every** registered language. The language is an *input*, not
a property of the deployment, so one deployment classifies English and Spanish job ads:

```bash
# English (default — unchanged behaviour when no language is sent)
curl -X POST localhost:5001/v1/classify -H 'content-type: application/json' \
  -d '{"text": "We need a head chef who can plan menus."}'

# Spanish — also accepts the taxonomy locale, e.g. "language": "AR-es"
curl -X POST localhost:5001/v1/classify -H 'content-type: application/json' \
  -d '{"text": "Se busca cocinero con experiencia en cocina.", "options": {"language": "es"}}'
```

Resolution order for a request: `options.language` → the API key's configured `language`
(set it per country in `user_configs`) → `TARGET_LANGUAGE` → `en`. An unregistered
language falls back with a warning rather than failing the job. The response's
`metadata.language` and `metadata.taxonomy_locale` record what actually ran.

Registered languages live in `backend/shared/shared/languages/`:

| File | What it holds |
|---|---|
| `__init__.py` | `LANGUAGE_REGISTRY` + locale normalisation (`AR-es`, `es_AR`, `spanish` → `es`) |
| `en_config.py` | English models and data-pack directory — the pre-language defaults |
| `es_config.py` | Spanish (Argentina, taxonomy locale `AR-es`) |

Per-language data and models are config, not code. `NER_MODEL_<LANG>`,
`LINKER_MODEL_<LANG>` and `TAXONOMY_MODEL_ID_<LANG>` override the config file; the bare
`NER_MODEL` / `LINKER_MODEL` still apply to every language, so existing deployments are
unaffected. `ENABLED_LANGUAGES` decides which models are loaded at startup rather than on
first use.

### Adding a language

1. Add the code to `LANGUAGE_REGISTRY` in `backend/shared/shared/languages/__init__.py`.
2. Copy `es_config.py` to `<code>_config.py` and set its models, locales and
   `taxonomy_locale`.
3. Generate its NEL v1 data pack from a taxonomy CSV export:

```bash
cd backend/nel
python scripts/build_nel_files.py --taxonomy-dir <taxonomy-export-dir> --language <code>
# optional: pre-compute the embedding caches instead of paying for them on first start
python scripts/build_nel_embeddings.py --language <code>
```

Packs live in `backend/nel/nel/files/<language>/` (`occupations_augmented.csv`,
`skills.csv`, `qualifications.csv`). Their `uuid` column is `UUIDHISTORY[-1]`, which is
**identical across taxonomy locales** — that is what lets a Spanish-linked entity resolve
to the same taxonomy entry in the reranker and matching service. A language that ships no
`qualifications.csv` falls back to the English one.

For `nel_v2` there is no data pack: point `TAXONOMY_MODEL_ID_<LANG>` at that locale's
model in the taxonomy platform and make sure its embeddings exist in the taxonomy Atlas
cluster.

> **Known gap for Spanish.** There is no Spanish job-NER checkpoint, so `es` extraction
> currently runs on `tabiya/roberta-base-job-ner` and will find few entities. This is
> flagged loudly at model load and per response
> (`metadata.model_is_language_specific: false`). Closing it is a `NER_MODEL_ES` change,
> not a code change.

## Contributing

Contributions are welcome! Please read our [Contributing Guide](./CONTRIBUTING.md) for local setup, testing, and Conventional Commits guidelines, and review our [Code of Conduct](./CODE_OF_CONDUCT.md).

If you discover a security vulnerability, please report it privately as described in our [Security Policy](./SECURITY.md) rather than opening a public issue.

## License

The code and model weights are licensed under the MIT License. See the [LICENSE](./LICENSE) file for details.

The [datasets](#datasets) are licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0). See the [DATA_LICENSE](./DATA_LICENSE) file for details.

## Datasets

### Occupations
- **Location**:  [backend/nel/nel/files/en/occupations_augmented.csv](backend/nel/nel/files/en/occupations_augmented.csv)
- **Source**: [ESCO dataset - v1.1.1](https://esco.ec.europa.eu/en/use-esco/download)
- **Description**: ESCO (European Skills, Competences, Qualifications and Occupations) is the European multilingual classification of Skills, Competences, and Occupations. This dataset includes information relevant to the occupations.
- **License**: Creative Commons Attribution 4.0 International see [DATA_LICENSE](./DATA_LICENSE) for details.
- **Modifications**: The columns retained are `alt_label`, `preferred_label`, `esco_code`, and `uuid`. Each alternative label has been separated into individual rows.

### Skills
- **Location**: [backend/mel/mel/files/en/skills.csv](backend/nel/nel/files/en/skills.csv)
- **Source**: [ESCO dataset - v1.1.1](https://esco.ec.europa.eu/en/use-esco/download)
- **Description**: ESCO (European Skills, Competences, Qualifications and Occupations) is the European multilingual classification of Skills, Competences and Occupations. This dataset includes information relevant to the skills.
- **License**: Creative Commons Attribution 4.0 International see [Data License](./DATA_LICENSE) for details.
- **Modifications**: The columns retained are `preferred_label` and `uuid`.

### Qualifications
- **Location**: [backend/mel/mel/files/en/qualifications.csv](backend/nel/nel/files/en/qualifications.csv)
- **Source**: [Official European Union EQF comparison website](https://europass.europa.eu/en/compare-qualifications)
- **Description**: This dataset contains EQF (European Qualifications Framework) relevant information extracted from the official EQF comparison website. It includes data strings, country information, and EQF levels. Non-English text was ignored.
- **License**: Please refer to the original source for [license information](https://europass.europa.eu/en/node/2161).
- **Modifications**: Non-English text was removed, and the remaining information was formatted into a structured database.

### Hahu Test
- **Location**: [inference/files/eval/redacted_hahu_test_with_id.csv](inference/files/eval/redacted_hahu_test_with_id.csv)  
- **Source**: [hahu_test](https://huggingface.co/datasets/tabiya/hahu_test)
- **Description**: This dataset consists of 542 entries chosen at random from the 11 general classification system of the Ethiopian hahu jobs platform. 50 entries were selected from each class to create the final dataset.
- **License**: Creative Commons Attribution 4.0 International see [Data License](./DATA_LICENSE) for details.
- **Modifications**: No modifications were made to the selected entries.

### House and Tech
- **Location**: 
  - [inference/files/eval/house_test_annotations.csv](inference/files/eval/house_test_annotations.csv)
  - [inference/files/eval/house_validation_annotations.csv](inference/files/eval/house_validation_annotations.csv)
  - [inference/files/eval/tech_test_annotations.csv](inference/files/eval/tech_test_annotations.csv)
  - [inference/files/eval/tech_validation_annotations.csv](inference/files/eval/tech_validation_annotations.csv)
- **Source**: Provided by [Decorte et al.](https://arxiv.org/abs/2209.05987)
- **Description**: The dataset includes the HOUSE and TECH extensions of the SkillSpan Dataset. In the original work by Decorte et al., the test and development entities of the SkillSpan Dataset were annotated into the ESCO model.
- **License**: MIT, Please refer to the original source.
- **Modifications**: The datasets were used as provided without further modifications.

### Qualification Mapping
- **Location**: [inference/files/eval/qualification_mapping.csv](inference/files/eval/qualification_mapping.csv)
- **Source**: Extended from the [Green Benchmark](https://github.com/acp19tag/skill-extraction-dataset) Qualifications
- **Description**: This dataset maps the Green Benchmark Qualifications to the appropriate EQF levels. Two annotators tagged the qualifications, resulting in a Cohen's Kappa agreement of 0.45, indicating moderate agreement.
- **License**: Creative Commons Attribution 4.0 International see [Data License](./DATA_LICENSE) for details.
- **Modifications**: Extended the dataset to include EQF level mappings, and the annotations were verified by two annotators.

### Access and Usage

To use these datasets, ensure you comply with the original dataset's license and terms of use. Any modifications made should be documented and attributed appropriately in your project.

For datasets requiring access tokens, such as those from HuggingFace 🤗, please contact the maintainers to obtain a read access token.

## Bibliography

A list on interesting and relevant material for reading:
* **GPT NER** [GPT-NER: Named Entity Recognition via Large Language Models](https://arxiv.org/pdf/2304.10428) (Shuhe Wang)
* **Skill Extraction with LLMs** [Rethinking Skill Extraction in the Job Market Domain using Large Language Models](https://arxiv.org/pdf/2402.03832) (Mike Zhang)
* **NER annotation with LLM** [LLMs Accelerate Annotation for Medical Information Extraction](https://proceedings.mlr.press/v225/goel23a)
* **Skills Entity Linking** Zhang, Mike, Rob van der Goot, and Barbara Plank. "Entity Linking in the Job Market Domain." arXiv preprint arXiv:2401.17979 (2024). 
* **Skills-ML** is an open-source Python library for developing and analyzing skills and competencies from unstructured text. (link: http://dataatwork.org/skills-ml/)   
* **SkillSpan**: Hard and Soft Skill Extraction from English Job Postings https://arxiv.org/abs/2204.12811 (Mike Zhang)
* **work2vec**: Using the full text of data from 200 million online job postings, we train and evaluate a natural language processing (NLP) model to learn the language of jobs. We analyze how jobs have changed in the past decade, and show how different words in the posting denote different occupations. We use this approach to create novel indexes of jobs, such as work-from-home ability. In ongoing work, we quantify the return to various skills. 
  
  https://digitaleconomy.stanford.edu/research/job2vec/
  https://digitaleconomy.stanford.edu/people/sarah-h-bana/
* **Data Science and ESCO** Insights into how ESCO is leveraging data-science techniques. https://esco.ec.europa.eu/en/about-esco/data-science-and-esco  
* **Machine Learning Assisted Mapping of Multilingual Occupational Data to ESCO**: A report that discusses the multilingual mapping
approach that the ESCO team established to support the maintenance of ESCO.  https://esco.ec.europa.eu/en/about-esco/publications/publication/machine-learning-assisted-mapping-multilingual-occupational
* **ESCO Publications**: Artificial intelligence & machine learning. https://esco.ec.europa.eu/en/about-esco/publications?f%5B0%5D=theme%3A109860&page=0  
