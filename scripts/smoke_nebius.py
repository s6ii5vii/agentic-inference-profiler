
import os
import time

from dotenv import load_dotenv
from openai import OpenAI
from langsmith.wrappers import wrap_openai

# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

API_KEY = os.getenv("NEBIUS_API_KEY")
MODEL = os.getenv(
    "NEBIUS_MODEL",
    "nvidia/Nemotron-3_5-Lightning"
)

LANGSMITH_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = os.getenv(
    "LANGSMITH_PROJECT",
    "agentic-profiler-dev"
)

if not API_KEY or API_KEY == "your_api_key_here":
    raise ValueError("Missing Nebius API key in .env")

if not LANGSMITH_KEY or LANGSMITH_KEY.startswith("paste_"):
    raise ValueError("Missing LangSmith API key in .env")

# ==========================================
# 2. CONNECT NEBIUS WITH LANGSMITH TRACING
# ==========================================

client = wrap_openai(
    OpenAI(
        api_key=API_KEY,
        base_url="https://api.tokenfactory.nebius.com/v1/",
        timeout=90.0,
        max_retries=1,
    )
)

print("=" * 50)
print("AGENTIC INFERENCE PROFILER")
print("=" * 50)

print(f"Model: {MODEL}")
print(f"LangSmith project: {LANGSMITH_PROJECT}")
print("Tracing configured")
print()

# ==========================================
# 3. SIMULATED AGENT EXECUTION TRACE
# ==========================================

agent_trace = """
An AI coding agent was asked to fix a Python bug.

Execution:
1. LLM reasoning: 2.1 seconds
2. Read file: 0.3 seconds
3. Run tests: failed (4.2 seconds)
4. Run same tests again: failed (4.1 seconds)
5. Run same tests again: failed (4.3 seconds)
6. LLM reasoning: 3.5 seconds

Total execution time: 18.5 seconds.

Measured breakdown:
- Test execution: 12.6 seconds (68.1%)
- LLM reasoning: 5.6 seconds (30.3%)
- File operations: 0.3 seconds (1.6%)

Task:
Explain the biggest measured bottleneck.
Recommend a specific improvement.
Do not invent causes unsupported by the trace.
"""

# ==========================================
# 4. SEND REQUEST TO NVIDIA NEMOTRON
# ==========================================

print("Sending request to NVIDIA Nemotron...")

start_time = time.perf_counter()

response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {
            "role": "system",
            "content": (
                "You are an AI agent performance engineer. "
                "Analyze measured execution traces. "
                "Treat supplied measurements as authoritative. "
                "Identify the largest measured bottleneck. "
                "Distinguish observations from hypotheses. "
                "Use three headings: "
                "BOTTLENECK, EVIDENCE, RECOMMENDATION. "
                "Keep the response under 120 words."
            ),
        },
        {
            "role": "user",
            "content": agent_trace,
        },
    ],
    max_tokens=400,
    temperature=0.0,
    extra_body={
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    },
)

latency = time.perf_counter() - start_time

# ==========================================
# 5. DISPLAY NEMOTRON'S ANALYSIS
# ==========================================

choice = response.choices[0]
answer = choice.message.content

print("\n=== NEMOTRON ANALYSIS ===")
print(answer or "No final answer returned.")

# ==========================================
# 6. DISPLAY ACTUAL API METRICS
# ==========================================

print("\n=== API PERFORMANCE METRICS ===")

print(f"Latency: {latency:.2f} seconds")

if response.usage:
    print(f"Input tokens: {response.usage.prompt_tokens}")
    print(f"Output tokens: {response.usage.completion_tokens}")
    print(f"Total tokens: {response.usage.total_tokens}")

print(f"Finish reason: {choice.finish_reason}")

if choice.finish_reason == "length":
    print("WARNING: Model response was truncated.")

# ==========================================
# 7. LANGSMITH INFORMATION
# ==========================================

print("\n=== LANGSMITH TRACING ===")

print(f"Project: {LANGSMITH_PROJECT}")
print("The instrumented request has completed.")
print("Check LangSmith to confirm trace delivery.")

print("\nTest completed!")

