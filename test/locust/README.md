 # Load testing with locust
 [![locust](https://img.shields.io/badge/locust-2.20.1-blue.svg)](https://locust.io/)
 [![python](https://img.shields.io/badge/python-3.9-blue.svg)](https://www.python.org/)

We are using [locust](https://locust.io/) to do load testing.

The load test class for each model server is defined in a file under /models directory.
All load tests are run from the same locustfile.py script.
We enable a load test for a model server to run just by adding the top level import statement for the load test file in
locustfile.py.
In our case we are automatically adding the import statements for all load test files under the model/ directory as long
as they are declared as python modules and their __init__.py has the appropriate import statement.

### Running all load tests
In order to run all load tests we run the following command:
```bash
locust
```
This will provide the load test results in the console and it will also run a comparison with the
previous recorded results (the ones that exist under the results/ directory).
The comparison matches rows by name. If a row changes by 10% or more, the test
exits with an error that shows the row and its baseline file. Every
`*_stats.csv` file directly in `results/` is a baseline. Files in
subdirectories of `results/` (for example `results/sweep/`) are not baselines,
so save exploratory runs there. To run without the comparison, add
`--skip-comparison` (or set `LOCUST_SKIP_COMPARISON=true`).


### Running a specific load test
Our load tests are defined in an hierarchical structure.
That means that by default all load tests are run.
If we want to run a specific load test we can do it by specifying the environment variable MODEL
to match one of the module names under the model/ directory
For example if we want to run the load tests for revertrisk models we run the following command:
```bash
MODEL=revertrisk locust
```

### Adding a new test
The first time we introduce a model server we need to do the following:
1. Create a new file under the models directory with the load test class and declare it as a python module
   by adding the appropriate import statement in the __init__.py file. (check the existing models for examples)
2. Run the load test and commit the `***_stats.csv` file under the results directory.

#### Example:
We add a new model named `mycoolmodel` under the models directory. The load test class is defined in the file
`mycoolmodel.py` and is named `MyCoolModelTest`. We add the following import statement in the __init__.py file:
```python
from .mycoolmodel import MyCoolModelTest  # noqa
```
We run the load test and commit the `mycoolmodel_stats.csv` file under the results directory.
```bash
MODEL=mycoolmodel locust --csv results/mycoolmodel
```

In a similar way we produced the results for the existing model servers with the following commands:
```bash
MODEL=revscoring locust --csv results/revscoring
MODEL=revertrisk locust --csv results/revertrisk
```

### Updating results after a change
In the case where we want to update the load test results for a specific server because we made a change in the
model server code that affects load and/or latencies we run the following command:
```bash
MODEL=revertrisk locust --csv results/revertrisk
```
and then commit the updated `revertrisk_stats.csv` file under the results directory.


## Huggingface models

To run a load test for a huggingface model, apart from MODEL we also need to specify the MODEL_NAME and the HOST.
This is done so that we can use the same locust model file for all deployed huggingface models.
Also the NAMESPACE is an optional environment variable that can be used to specify the namespace of the model server.
```bash
MODEL=huggingface MODEL_NAME=gemma2 HOST=gemma2-27b-it locust
```


## Semantic highlighting

This one is not imported by `models/__init__.py`, because the service has no
staging deployment yet, so a plain `locust` run would only record failures for
it. Ask for it by name:

```bash
MODEL=semantic_highlighting locust --passages 10
```

It replays real kNN retrieval output from `data/pure_knn_10.json`, and
`--passages N` sets how many passages ride in one request — the client half of
`SH_BATCH_SIZE`, and the knob worth sweeping. See
[the model README](../../src/models/semantic_highlighting/README.md#load-testing)
for what the corpus looks like and how to read the numbers.

## Decision models (clef-flash)

This one is not imported by `models/__init__.py` either: clef-flash runs only
on ml-serve-eqiad, so it has no staging deployment. Ask for it by name and
point it at eqiad:

```bash
MODEL=decision_models locust --host https://inference.svc.eqiad.wmnet:30443 -u 8
```

It sends the T440223 text example requests, with the noul, choice and score
questions in turn. Against a local container, set the model name that
`model.py` uses by default:

```bash
MODEL=decision_models MODEL_NAME=clef-flash locust --host http://localhost:8080 -u 8
```

The examples are short, about 150 input tokens. `--input-tokens N` adds
fictional wikitext to each state until a request has about N input tokens, and
the test prints the real `usage.input_tokens` at the end. Each N gets its own
row in the stats. The server truncates input above 16,384 tokens.

```bash
MODEL=decision_models MODEL_NAME=clef-flash locust --host http://localhost:8080 -u 8 --input-tokens 12000
```

## Policy violation (cope-b-a4b)

This one is not imported by `models/__init__.py` either: cope-b-a4b has no
staging deployment. By default it targets the copy in the `experimental`
namespace on ml-serve-eqiad, so the load does not reach the production service
in `llm`:

```bash
MODEL=cope_b locust --host https://inference.svc.eqiad.wmnet:30443 --users 2 --run-time 5m
```

It sends the 100 synthetic requests from
`data/cope_b_synthetic.json` (about 2,500 prompt tokens each, 1 output token,
5 fictional policies). Each request gets a unique first line in `content`, so
the vLLM prefix cache can keep the policy but not the full prompt.

## Decision models (clef-omni)

Clef-Omni is served by native vLLM at `/v1/systemone`. It has its own package,
not a class in `decision_models`: `MODEL=decision_models` starts every class in
that package, so a Clef-Omni test would also send load to production
clef-flash. By default the test targets the copy in the `experimental`
namespace on ml-serve-eqiad:

```bash
MODEL=clef_omni locust --host https://inference.svc.eqiad.wmnet:30443 -u 4 --category 20k
```

`--category` selects the request type. Locust shows one row for each category
and question count, for example `/v1/systemone [20k 1q]`:

| Category | Request |
|---|---|
| `short` | The three T440223 examples (about 150 tokens), the same inputs as clef-flash |
| `2k`, `8k`, `20k`, `60k` | Different fictional articles from `data/cope_b_synthetic.json`, joined to about this many tokens |
| `image` | One generated 640×480 PNG as a `data:` URL and a short state |
| `mixed` (default) | All of the above in one run, with the weights in `MIXED_REQUESTS` |

Give more than one category to send only these categories in one run. The
test then uses the rows of `MIXED_REQUESTS` for these categories, with their
weights and question counts, and ignores `--questions`:

```bash
MODEL=clef_omni locust --host https://inference.svc.eqiad.wmnet:30443 -u 4 --category short 2k
```

Use one category per run for the main results and for tuning. Latency goes
from under a second (`short`) to about 30 s (`60k`), so the `Aggregated` row of
a mixed run mostly shows the request mix.

`--questions N` (1 to 64, default 1) sets the questions per request. The
questions are the five cope-b policies as `noul` questions and the three
T440223 questions, repeated with unique IDs above eight.

Each state starts with a unique line, because vLLM caches prompt prefixes by
default. At the end the test prints a table with one line for each row and a
total. The table shows the real `usage.input_tokens` (mean, min and max), the
throughput (requests/s, questions/s and input tokens/s) and, where the test
knows the correct answer (one cope-b article, or the image colour), how many
`noul` answers match it. It counts only successful requests, and the elapsed
time includes the ramp-up.

After the move to the `llm` namespace, set the names:

```bash
NS=llm HOST=llm-clef-omni MODEL_NAME=llm-clef-omni MODEL=clef_omni locust --host https://inference.svc.eqiad.wmnet:30443 -u 4 --category 20k
```

A local vLLM server, for example on ML-Lab, ignores the Host header:

```bash
MODEL=clef_omni locust --host http://localhost:8000 -u 1 --category short
```

## Running load tests using the Makefile

### 1. Build
This build process will: set up a Python virtual environment, install dependencies, run locust load tests for the specified model isvc, and update csv results in `results/model_name.csv`.
```bash
MODEL_LOCUST_DIR="logo_detection" make run-locust-test
```

### 2. Remove
If you would like to remove the setup run:
```bash
make clean
```

## Create new test dataset

You can use `get_recent_revision_info()` in utils.py to create a test dataset from recent Wikipedia revisions.

For example, to fetch the 30 most recent English Wikipedia revisions and save them for load testing, run:

```bash
python utils.py get_recent_revision_info 30 en true
```

The function takes three parameters: the number of revisions to fetch, the Wikipedia language code, and whether to save results to a file.

When saving is enabled, it creates a TSV file in `data/recentchanges_<language>.tsv` containing three columns: `lang`, `rev_id`, and `page_title`.
