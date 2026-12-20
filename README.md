# Phone Shop Assistant
An AI shop assistant for a phone shop. It answers policy questions (RAG)
and gives exact prices and totals (tools).

## How it works
- Policy questions: search in policy.txt with embeddings (RAG)
- Price, stock, delivery, coupons: Python tools (rules are in code)
- Safety: coupon-only discounts, prompt-injection tests, friendly errors

## AI tools used
- Gemini API (gemini-3.5-flash-lite, gemini-embedding-001)
- Claude (learning, code review)   <- write the truth about every AI tool you used

## Run locally
pip install -r requirements.txt
streamlit run shop_agent.py

## Tests
python eval_shop.py