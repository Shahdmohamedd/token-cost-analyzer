"""
Chat Completion API + Automated Token & Cost Analysis
Model: gpt-6-luna (OpenAI)

Usage:
    python main.py                          # run the demo prompts
    python main.py "What is a token?"       # your own prompt
    python main.py --file prompts.txt       # one prompt per line
    python main.py --budget 0.001           # stop before spending more than $0.001
    python main.py --chat                   # type your own questions live
"""

from __future__ import annotations  # lets "float | None" work on Python 3.7+

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime

from dotenv import load_dotenv
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL = "gpt-6-luna"

# USD per 1 MILLION tokens (OpenAI standard tier, checked Nov 2026)
PRICING = {
    "gpt-6-luna": {"input": 0.10, "cached_input": 0.01, "output": 0.50},
}

LOG_FILE = "usage_log.csv"

DEMO_PROMPTS = [
    "What is a token in large language models? Answer in one sentence.",
    "Explain the difference between input tokens and output tokens and why output costs more.",
    "Write a 150-word explanation of how API pricing per million tokens works, with an example.",
]


# ---------------------------------------------------------------------------
# Token estimation & cost
# ---------------------------------------------------------------------------
def estimate_tokens(messages: list[dict]) -> int:
    """Estimate input tokens BEFORE the call. The API's `usage` is the real count."""
    try:
        import tiktoken
        try:
            enc = tiktoken.encoding_for_model(MODEL)
        except KeyError:
            enc = tiktoken.get_encoding("o200k_base")  # new models may not be registered yet
        return sum(4 + len(enc.encode(m["content"])) for m in messages) + 2
    except ImportError:
        return sum(len(m["content"]) for m in messages) // 4  # ~4 chars per token


def calculate_cost(input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> tuple[float, float]:
    """Return (input_cost, output_cost) in USD. Cached tokens use the cheaper rate."""
    p = PRICING[MODEL]
    input_cost = ((input_tokens - cached_tokens) * p["input"]
                  + cached_tokens * p["cached_input"]) / 1_000_000
    output_cost = output_tokens * p["output"] / 1_000_000
    return input_cost, output_cost


# ---------------------------------------------------------------------------
# One call's data
# ---------------------------------------------------------------------------
@dataclass
class CallRecord:
    prompt: str
    estimated_input: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    input_cost: float
    output_cost: float
    latency_s: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def total_cost(self) -> float:
        return self.input_cost + self.output_cost


# ---------------------------------------------------------------------------
# The analyzer
# ---------------------------------------------------------------------------
class ChatCostAnalyzer:
    def __init__(self, api_key: str, budget: float | None = None):
        # max_retries: the SDK retries rate limits / server errors automatically
        self.client = OpenAI(api_key=api_key, max_retries=3, timeout=60)
        self.budget = budget
        self.records: list[CallRecord] = []

    @property
    def spent(self) -> float:
        return sum(r.total_cost for r in self.records)

    def ask(self, prompt: str, max_tokens: int = 500) -> str | None:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        estimated = estimate_tokens(messages)

        # Budget guard: check the WORST case (all max_tokens used) before sending.
        if self.budget is not None:
            worst = sum(calculate_cost(estimated, max_tokens))
            if self.spent + worst > self.budget:
                print(f"\n[!] Skipped: worst-case cost ${worst:.6f} would exceed "
                      f"the ${self.budget} budget (spent ${self.spent:.6f}).")
                return None

        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=MODEL, messages=messages, max_completion_tokens=max_tokens,
        )
        latency = time.perf_counter() - start

        usage = response.usage
        cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        reasoning = getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", 0) or 0
        in_cost, out_cost = calculate_cost(usage.prompt_tokens, usage.completion_tokens, cached)

        record = CallRecord(prompt, estimated, usage.prompt_tokens, cached,
                            usage.completion_tokens, reasoning, in_cost, out_cost, latency)
        self.records.append(record)
        self.save_to_csv(record)
        self.print_call(record)
        return response.choices[0].message.content

    @staticmethod
    def save_to_csv(r: CallRecord) -> None:
        new_file = not os.path.exists(LOG_FILE)
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["timestamp", "model", "prompt", "estimated_input", "input_tokens",
                                 "cached_tokens", "output_tokens", "reasoning_tokens",
                                 "total_cost_usd", "latency_s"])
            writer.writerow([r.timestamp, MODEL, r.prompt[:80], r.estimated_input, r.input_tokens,
                             r.cached_tokens, r.output_tokens, r.reasoning_tokens,
                             f"{r.total_cost:.8f}", f"{r.latency_s:.2f}"])

    @staticmethod
    def print_call(r: CallRecord) -> None:
        print("-" * 50)
        print(f"  Input tokens  : {r.input_tokens:>7}  (estimated {r.estimated_input}, cached {r.cached_tokens})")
        print(f"  Output tokens : {r.output_tokens:>7}  (reasoning {r.reasoning_tokens})")
        print(f"  Total tokens  : {r.total_tokens:>7}")
        print(f"  Cost          : ${r.total_cost:.8f}  (in ${r.input_cost:.8f} + out ${r.output_cost:.8f})")
        print(f"  Latency       : {r.latency_s:.2f}s")
        print("-" * 50)

    def print_summary(self) -> None:
        if not self.records:
            print("\nNo calls were completed.")
            return
        n = len(self.records)
        avg = self.spent / n
        out_share = sum(r.output_cost for r in self.records) / self.spent * 100
        top = max(self.records, key=lambda r: r.total_cost)

        print("\n" + "=" * 50)
        print("  SESSION SUMMARY")
        print("=" * 50)
        print(f"  Calls               : {n}")
        print(f"  Input tokens        : {sum(r.input_tokens for r in self.records)}")
        print(f"  Output tokens       : {sum(r.output_tokens for r in self.records)}")
        print(f"  Total cost          : ${self.spent:.8f}")
        print(f"  Average cost / call : ${avg:.8f}")
        print(f"  Output share of cost: {out_share:.1f}%")
        print(f"  Most expensive call : \"{top.prompt[:35]}...\"")
        print(f"  1,000 similar calls : ${avg * 1000:.4f}")
        print(f"  Log file            : {LOG_FILE}")
        print("=" * 50)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Chat Completion API token & cost analyzer")
    parser.add_argument("prompts", nargs="*", help="Prompts to send (default: demo prompts)")
    parser.add_argument("--file", help="Text file with one prompt per line")
    parser.add_argument("--max-tokens", type=int, default=500, help="Max output tokens per call")
    parser.add_argument("--budget", type=float, help="Max total spend in USD")
    parser.add_argument("--chat", action="store_true",
                        help="Interactive mode: type your questions, 'exit' to finish")
    return parser.parse_args()


def chat_prompts():
    """Yield questions typed by the user until they type 'exit' (or press Ctrl+C)."""
    print("Chat mode - type your question, or 'exit' to see the summary.")
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if text.lower() in {"exit", "quit"}:
            return
        if text:
            yield text


def main() -> None:
    args = parse_args()
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        sys.exit("ERROR: OPENAI_API_KEY not found. Put it in a .env file (see .env.example).")

    if args.chat:
        prompts = chat_prompts()
    else:
        prompts = list(args.prompts)
        if args.file:
            with open(args.file, encoding="utf-8") as f:
                prompts += [line.strip() for line in f if line.strip()]
        prompts = prompts or DEMO_PROMPTS

    analyzer = ChatCostAnalyzer(api_key, budget=args.budget)
    for prompt in prompts:
        if not args.chat:  # in chat mode the question is already on screen
            print(f"\n>>> {prompt}")
        try:
            answer = analyzer.ask(prompt, args.max_tokens)
            if answer is None:  # blocked by the budget
                break
            print(f"<<< {answer}")
        except Exception as e:  # wrong key, no credit, network down after retries...
            print(f"[x] Request failed: {e}")

    analyzer.print_summary()


if __name__ == "__main__":
    main()