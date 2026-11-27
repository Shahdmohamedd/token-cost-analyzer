# Chat Completion API: Token & Cost Analyzer

A Python script that sends prompts to OpenAI's Chat Completions API (`gpt-6-luna`) and automatically calculates the **tokens used** and the **cost** of each request.

## Features
- Estimates input tokens before sending (`tiktoken`)
- Reads real token usage from the API: input, cached, output, reasoning
- Calculates the cost of each call in USD
- **Budget guard:** skips any call that could exceed your spending limit, before it is sent
- Automatic retries on rate limits and server errors
- Prompts from the command line, from a file, or typed live in chat mode
- Saves every call to `usage_log.csv` and prints a session summary

## Pricing (per 1M tokens)
| Model | Input | Cached Input | Output |
|---|---|---|---|
| gpt-6-luna | $0.10 | $0.01 | $0.50 |

## Setup
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```
Add your key to `.env`:
```
OPENAI_API_KEY=sk-your-key-here
```

## Run
```bash
python main.py                         # demo prompts
python main.py "What is a token?"      # your own prompt
python main.py --file prompts.txt      # prompts from a file
python main.py --budget 0.001          # spending limit in USD
python main.py --max-tokens 200        # limit answer length
python main.py --chat                  # type your questions live ('exit' to finish)
```

## Example Output
```
Input tokens  :      32  (estimated 34, cached 0)
Output tokens :      27  (reasoning 0)
Total tokens  :      59
Cost          : $0.00001670
Latency       : 0.84s
```

## Files
| File | Description |
|---|---|
| `main.py` | The main script |
| `prompts.txt` | Sample prompts |
| `requirements.txt` | Dependencies |
| `.env.example` | API key template |

> `.env` is in `.gitignore`, so your API key is never uploaded.

## Author
**Mai Abd El-Mohsen**
