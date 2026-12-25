# TicketPilot: Week 2 Multi-Tool Triage Agent

Educational support-ticket agent built with Python and OpenAI Chat Completions function calling. All tickets and order data are **fictional**. Extend your Week 1 repo with these files, retaining any earlier work.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
export OPENAI_API_KEY="your-key"  # PowerShell: $env:OPENAI_API_KEY="your-key"
python agent.py
```

Set `OPENAI_MODEL` if needed; calls require a valid API key and may incur charges.
Quick test: `python agent.py --limit 2`.
Offline tests: `python -m unittest -v`.

## Tools

- `classify_ticket_category(text)`: keyword rules, billing / shipping / bug / other.
- `lookup_order_status(order_id)`: Week 1-style order lookup against `orders.json`.
- `check_refund_eligibility(order_id)`: illustrative 30-day eligibility policy; does not issue refunds.

## Agent loop and guardrails

An LLM decides which tool calls to request for each ticket. The Python loop executes requested calls, logs names, arguments and results, appends outputs, then asks the model again. **At most five rounds of requested tools** are executed. On the sixth turn tools are disabled, allowing a final answer; any invalid answer falls back to a neutral human-review reply. Customer replies must not pretend to execute refunds or fix bugs.

## Validation and manual review

1. Run `python -m unittest -v` for offline classifier, eligibility and round-cap checks.
2. Run `python agent.py` for all 12 fictional tickets and inspect console logs and `results.json`.
3. Verify ticket T02 calls classification, order lookup, **and** refund eligibility.
4. Check T05 as shipping, T04 as bug, and T07 as other.
5. Compare outputs against the ticket data. Correct prompt/tool descriptions if a tool is skipped, then rerun and document an actual before/after example below. Model behavior varies, so this is a manual verification step.

**Prompt correction example to test:** A vague prompt may let the agent answer a refund question based on order status alone. This solution explicitly says *always call both lookup_order_status and check_refund_eligibility before refund replies.* Record real observations after running the model; do not describe this as a verified failure without evidence.

**Manual review log (fill in after live run):**

| Ticket | Initial mistake observed | Prompt/tool revision | Rerun verified? |
|---|---|---|---|
| | | | |

## Demo and submission

Show `python agent.py`, a refund ticket with multiple tools, and `python -m unittest -v` in a 30–60 second capture or 2–3 screenshots. Commit to your **Week 1 repo**, push to GitHub, share the project link in the LinkedIn post, tag @SkillMe, and submit the **LinkedIn post link** on your dashboard.

Reference: [OpenAI function calling documentation](https://developers.openai.com/api/docs/guides/function-calling).
